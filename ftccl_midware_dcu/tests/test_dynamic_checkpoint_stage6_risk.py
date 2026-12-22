# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Verify prospective calibration and task-level risk fallback."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from math import log
from pathlib import Path
import sys

import pytest

_MIDDLEWARE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_MIDDLEWARE / "python"))
from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint import risk_model as risk
from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint.cluster_manager_adapter import (
    ClusterManagerAdapter,
)


_SAMPLES = _MIDDLEWARE / "experiments/dynamic_checkpoint/stage6/samples"
_AS_OF = datetime(2026, 12, 10, 4, tzinfo=timezone.utc)
_BEGIN = _AS_OF - timedelta(days=2)
_END = _BEGIN + timedelta(hours=10)


def evidence():
    exposures = tuple(risk.NodeExposure(node, _BEGIN, _END, _END) for node in ("dcu-a", "dcu-b"))
    incidents = tuple(
        risk.NodeIncident(f"incident-{hour}", "dcu-a", stamp, stamp, stamp + timedelta(minutes=1), True, True)
        for hour, stamp in ((2, _BEGIN + timedelta(hours=2)), (7, _BEGIN + timedelta(hours=7)))
    )
    windows = tuple(risk.ScoredExposure(exposure, _BEGIN - timedelta(seconds=1), score)
                    for exposure, score in zip(exposures, (1.0, 0.0)))
    return risk.RiskHistorySnapshot(exposures, incidents, windows)


def producer_view():
    reader = ClusterManagerAdapter(_SAMPLES / "blacklist.json", _SAMPLES / "node_snapshots.json",
                                   naive_timezone="Asia/Shanghai")
    return reader.read(("dcu-a", "healthy"), as_of=_AS_OF)


def config(tmp_path, **overrides):
    values = {"history_dir": str(tmp_path), "score_scale": 6.0, "min_node_hours": 10.0,
              "coverage_confirmed": True, "shared_rollback_per_hour": 0.04, "min_calibration_events": 2}
    return risk.ClusterRiskConfig(**(values | overrides))


def test_labeled_node_hours_and_prospective_scores_fit_the_historical_coefficient():
    history = evidence()
    base = risk.pooled_node_base_rate(history.exposures, history.incidents, as_of=_AS_OF,
                                      source="test", coverage_confirmed=True)
    fitted = risk.fit_score_calibration(base, history.scored, history.incidents, as_of=_AS_OF, min_events=2)
    assert base.rate == pytest.approx(0.1)
    assert fitted.score_beta == pytest.approx(log(2))
    assert fitted.fit_end == _END
    assert fitted.available_at == _END

    after_outcome = replace(history.scored[0], score_at=_BEGIN + timedelta(hours=9))
    assert risk.fit_score_calibration(base, (after_outcome, history.scored[1]), history.incidents,
                                      as_of=_AS_OF, min_events=2) is None
    assert risk.fit_score_calibration(base, history.scored, history.incidents, as_of=_AS_OF,
                                      min_events=3) is None


def test_aggregate_uses_layout_and_skips_absent_score_without_zero_imputation(tmp_path):
    prior = risk.explicit_task_rate(0.7, scope="task_rollback")
    estimate, detail = risk.select_task_risk(
        prior, producer_view(), evidence(), config(tmp_path), as_of=_AS_OF,
    )
    assert estimate.rate == pytest.approx(0.34)
    assert detail["original_task_rate"] == 0.7
    assert detail["nodes"]["dcu-a"]["adjustment"] == "score"
    assert detail["nodes"]["healthy"]["adjustment"] == "base"
    assert detail["nodes"]["healthy"]["normalized_score"] is None
    assert detail["base"]["events"] == 2 and detail["base"]["exposure_hours"] == 20


@pytest.mark.parametrize("reason", ("missing_shared_risk", "unverified_history", "missing_blacklist", "not_enough_hours"))
def test_incomplete_evidence_uses_task_fallback_unchanged(tmp_path, reason):
    view, settings, data = producer_view(), config(tmp_path), evidence()
    if reason == "missing_shared_risk":
        settings = replace(settings, shared_rollback_per_hour=None)
    elif reason == "unverified_history":
        data = replace(data, unknown_incidents=("unreconciled",))
    elif reason == "not_enough_hours":
        settings = replace(settings, min_node_hours=100)
    else:
        view = replace(view, blacklist_status="missing")

    prior = risk.explicit_task_rate(0.5, scope="task_rollback")
    estimate, detail = risk.select_task_risk(prior, view, data, settings, as_of=_AS_OF)
    assert estimate is prior
    assert detail["reason"] == reason
    unknown, _ = risk.select_task_risk(None, view, data, settings, as_of=_AS_OF)
    assert unknown is None


def test_experimental_beta_is_explicit_and_never_a_production_calibration(tmp_path):
    with pytest.raises(ValueError, match="experiment"):
        config(tmp_path, experimental_score_beta=log(3))
    settings = config(tmp_path, experiment=True, experimental_score_beta=log(3), min_calibration_events=5)
    estimate, detail = risk.select_task_risk(None, producer_view(), evidence(), settings, as_of=_AS_OF)
    assert estimate.rate == pytest.approx(0.44)
    assert detail["calibration"]["source"] == "experimental_config"
    assert detail["calibration"]["version"] == 1
