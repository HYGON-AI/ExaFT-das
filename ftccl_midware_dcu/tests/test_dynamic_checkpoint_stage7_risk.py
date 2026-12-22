# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Exercise prospective telemetry calibration and per-node model selection."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from itertools import product
from math import log
from pathlib import Path
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint import risk_model as risk
from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint.cluster_manager_adapter import (
    ClusterManagerView, NodeScore, TelemetrySample,
)


START = datetime(2026, 11, 20, tzinfo=timezone.utc)
NOW = START + timedelta(days=2)
FEATURES = ("score", "nhc_abnormal", "hcu_vram")


def historical_cohort():
    exposures, incidents, windows = [], [], []
    for index, (score, health, hardware) in enumerate(product((0, 1), repeat=3)):
        node = f"historical-{index}"
        end = START + timedelta(hours=10)
        exposure = risk.NodeExposure(node, START, end, end)
        exposures.append(exposure)
        windows.append(risk.ScoredExposure(exposure, START, score,
                                           {"nhc_abnormal": health, "hcu_vram": hardware}))
        for count in range(2**score * 2**health * 3**hardware):
            stamp = START + timedelta(minutes=count + 1)
            incidents.append(risk.NodeIncident(f"{node}:{count}", node, stamp, stamp, end, True, True))
    # Include the confirmed exposure from jobs that lacked usable telemetry.
    for index in range(7):
        end = START + timedelta(hours=40)
        exposures.append(risk.NodeExposure(f"unmonitored-{index}", START, end, end))
    return risk.RiskHistorySnapshot(tuple(exposures), tuple(incidents), tuple(windows))


def readings():
    good = TelemetrySample(NOW - timedelta(seconds=1), NOW + timedelta(minutes=1), {},
                           {"nhc_abnormal": 1.0})
    hardware = replace(good, normalized={"hcu_vram": 1.0, "hcu_utilization": 0.9})
    return ClusterManagerView("ok", NOW, "ok", {"both": NodeScore("scored", score=100.0),
                              "hardware": NodeScore("missing_node"), "neither": NodeScore("missing_node")},
                              (), hardware={"both": hardware, "hardware": hardware}, health={"both": good})


def settings(tmp_path, mode):
    return risk.ClusterRiskConfig(history_dir=str(tmp_path), score_scale=100, min_node_hours=1,
                                  shared_rollback_per_hour=0.04, coverage_confirmed=True,
                                  experiment=True, risk_mode=mode, hw_detail_dir=str(tmp_path / "detail"))


def test_joint_calibration_uses_prior_observations_and_has_identifiable_coefficients():
    history = historical_cohort()
    base = risk.pooled_node_base_rate(history.exposures, history.incidents, as_of=NOW,
                                     source="controlled", coverage_confirmed=True)
    calibration = risk.fit_risk_calibration(base, history.scored, history.incidents, FEATURES,
                                            as_of=NOW, min_events=3)
    assert base.rate == pytest.approx(0.1)
    assert calibration.score_beta == pytest.approx(log(2))
    assert calibration.feature_betas == pytest.approx({"nhc_abnormal": log(2), "hcu_vram": log(3)})
    assert calibration.events == 36
    collinear = tuple(replace(row, features={"nhc_abnormal": row.normalized_score, "hcu_vram": 1.0})
                      for row in history.scored)
    assert risk.fit_risk_calibration(base, collinear, history.incidents, FEATURES,
                                    as_of=NOW, min_events=3) is None
    late = tuple(replace(row, score_at=row.interval.end) for row in history.scored)
    assert risk.fit_risk_calibration(base, late, history.incidents, FEATURES,
                                    as_of=NOW, min_events=3) is None


def test_calibration_does_not_join_telemetry_from_a_different_training_attempt():
    history = historical_cohort()
    base = risk.pooled_node_base_rate(history.exposures, history.incidents, as_of=NOW,
                                     source="controlled", coverage_confirmed=True)
    windows = tuple(replace(row, interval=replace(row.interval, attempt_id=("monitored", 0)))
                    for row in history.scored)
    incidents = tuple(replace(label, attempt_id=("monitored", 0)) for label in history.incidents)
    shared_node = next(label for label in incidents if label.node == "historical-7")
    separate = replace(shared_node, incident_id="another-job", attempt_id=("unmonitored", 0))
    fit = risk.fit_risk_calibration(base, windows, (*incidents, separate), FEATURES, as_of=NOW, min_events=3)
    assert fit.events == len(incidents)
    assert fit.score_beta == pytest.approx(log(2))


@pytest.mark.parametrize("mode, expected", [
    ("A", ("A", "A", "A")), ("B", ("B", "A", "A")), ("C", ("C", "C", "A")),
    ("D", ("D", "C", "A")), ("auto", ("D", "C", "A")),
])
def test_mode_selection_degrades_independently_per_node(tmp_path, mode, expected):
    view = readings()
    if mode == "C":
        view = replace(view, blacklist_status="missing", health={},
                       nodes={node: NodeScore("missing_node") for node in view.nodes})
    rate, evidence = risk.select_task_risk(None, view, historical_cohort(), settings(tmp_path, mode), as_of=NOW)
    assert rate.valid
    assert tuple(evidence["nodes"][node]["mode"] for node in ("both", "hardware", "neither")) == expected
    assert evidence["nodes"]["neither"]["rollback_per_hour"] == pytest.approx(0.1)
    assert evidence["nodes"]["neither"]["normalized_score"] is None
    assert "hcu_utilization" not in evidence["nodes"]["both"]["applied_features"]
    if mode in ("D", "auto"):
        assert evidence["nodes"]["both"]["rollback_per_hour"] == pytest.approx(1.2)


def test_expired_and_unfitted_measurements_preserve_a_valid_fallback(tmp_path):
    config = settings(tmp_path, "auto")
    history = historical_cohort()
    view = readings()
    original = risk.explicit_task_rate(0.3, scope="task_rollback")
    selected, evidence = risk.select_task_risk(original, view, history, config, as_of=NOW + timedelta(minutes=2))
    assert evidence["nodes"]["both"]["mode"] == "B"
    assert evidence["nodes"]["hardware"]["mode"] == "A"
    assert selected.valid
    picked, evidence = risk.select_task_risk(original, view, replace(history, scored=()), config, as_of=NOW)
    assert picked.rate == pytest.approx(0.34)
    assert all(node["mode"] == "A" for node in evidence["nodes"].values())
    absent, _ = risk.select_task_risk(original, view, risk.RiskHistorySnapshot(), config, as_of=NOW)
    assert absent is original


def test_async_expiry_keeps_fresh_telemetry_on_other_nodes(tmp_path):
    config = settings(tmp_path, "auto")
    source = risk.RuntimeClusterRisk(config, "production-shaped-trial", 0, max_age_seconds=5)
    view = readings()
    view = replace(view, nodes={node: NodeScore("missing_node") for node in view.nodes},
                   health={"both": replace(view.health["both"], expires_at=NOW + timedelta(seconds=3))})
    source.adapter.read = lambda nodes, as_of: view
    source.history.read = lambda as_of: historical_cohort()
    original = risk.explicit_task_rate(0.7, scope="task_rollback")
    nodes = tuple(view.nodes)
    now_ns = int(NOW.timestamp()) * 1_000_000_000
    try:
        source.poll(original, nodes, now_ns)
        deadline = time.monotonic() + 2
        while source.ready is None and time.monotonic() < deadline:
            time.sleep(0.005)
        selected, details = source.poll(original, nodes, now_ns + 4_000_000_000)
        assert selected.source == "cluster_manager_experiment"
        assert details["nodes"]["both"]["mode"] == details["nodes"]["hardware"]["mode"] == "C"
    finally:
        source.close()


def test_telemetry_history_starts_when_read_and_stops_at_measurement_expiry(tmp_path):
    history = risk.RiskHistory(settings(tmp_path, "auto"))
    read_at = START + timedelta(minutes=1)
    expires = START + timedelta(minutes=2)
    end = START + timedelta(minutes=3)
    to_ns = lambda instant: int(instant.timestamp()) * 1_000_000_000
    sample = TelemetrySample(START, expires, {"hcu": {"card0": {"vram": 90}}},
                             {"hcu_vram": 0.9, "hcu_utilization": 0.2})
    history.record_progress("picked", 0, "a", to_ns(START), to_ns(end), 9)
    history.record_scores("picked", 0, to_ns(read_at), {"a": 0.4},
                          telemetry={"a": {"hardware": sample.as_record()}})
    rows = risk.RiskHistory(history.config).read(as_of=end).scored
    assert len(rows) == 2
    assert rows[0].interval.start == read_at and rows[0].interval.end == expires
    assert rows[0].features == {"hcu_vram": 0.9}
    assert rows[1].interval.start == expires and not rows[1].features
    assert rows[1].normalized_score == 0.4
