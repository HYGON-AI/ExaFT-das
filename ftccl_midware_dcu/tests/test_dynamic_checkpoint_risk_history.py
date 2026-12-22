# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Persist known training exposure and join explicit root-cause evidence."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

_MIDDLEWARE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_MIDDLEWARE / "python"))
from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint import risk_model as risk


_START = datetime(2026, 12, 10, 1, tzinfo=timezone.utc)


def ns(instant):
    return int(instant.timestamp()) * 1_000_000_000


def settings(tmp_path, **overrides):
    return risk.ClusterRiskConfig(**({"history_dir": str(tmp_path), "score_scale": 100,
                                    "min_node_hours": 1, "coverage_confirmed": True} | overrides))


def test_history_persists_across_runs_and_requires_verified_root_cause(tmp_path):
    labels = tmp_path / "incident-labels.json"
    cfg = settings(tmp_path, incident_labels_path=str(labels))
    history = risk.RiskHistory(cfg)
    one = _START + timedelta(hours=1)
    two = _START + timedelta(hours=2)
    three = _START + timedelta(hours=3)
    history.record_progress("task-a", 0, "node-a", ns(_START), ns(one), 12)
    history.record_scores("task-a", 0, ns(_START), {"node-a": 0.4})
    history.record_failure("task-a", 0, "node-a", ns(one))

    incident_id = risk.RiskHistory.incident_id("task-a", 0)
    assert history.read(as_of=two).unknown_incidents == (incident_id,)
    history.record_restore("task-a", 0, loaded_step=8, previous_step=12, observed_ns=ns(two))
    history.record_progress("task-a", 1, "node-a", ns(two), ns(three), 15)
    history.record_progress("task-b", 0, "node-b", ns(two), ns(three), 15)
    assert risk.RiskHistory(cfg).read(as_of=three).unknown_incidents == (incident_id,)

    labels.write_text(json.dumps({"version": 1, "experiment": False, "labels": [{
        "incident_id": incident_id, "node": "node-a", "independent_node_fault": True,
        "occurred_at": one.isoformat(), "observed_at": two.isoformat(), "source": "verified test label",
    }]}))
    result = risk.RiskHistory(cfg).read(as_of=three)
    assert not result.unknown_incidents
    assert {span.node for span in result.exposures} == {"node-a", "node-b"}
    assert len(result.exposures) == 3
    assert result.incidents[0].rolled_back is True and result.incidents[0].independent_node_fault is True
    assert risk.pooled_node_base_rate(result.exposures, result.incidents, as_of=three,
                                    source="test", coverage_confirmed=True).events == 1
    assert result.scored[0].normalized_score == 0.4
    assert result.scored[0].score_at == _START


def test_scores_after_fault_onset_are_excluded_even_with_delayed_launcher_receipt(tmp_path):
    labels = tmp_path / "incident-labels.json"
    history = risk.RiskHistory(settings(tmp_path, incident_labels_path=str(labels)))
    onset = _START + timedelta(hours=1)
    receipt = onset + timedelta(minutes=3)
    restore = receipt + timedelta(seconds=30)
    history.record_progress("task", 0, "node", ns(_START), ns(onset), 19)
    history.record_scores("task", 0, ns(_START), {"node": 0.2})
    history.record_scores("task", 0, ns(onset + timedelta(seconds=1)), {"node": 1.0})
    history.record_failure("task", 0, "node", ns(receipt))
    history.record_restore("task", 0, loaded_step=17, previous_step=19, observed_ns=ns(restore))
    labels.write_text(json.dumps({"version": 1, "experiment": False, "labels": [{
        "incident_id": history.incident_id("task", 0), "node": "node", "independent_node_fault": True,
        "occurred_at": onset.isoformat(), "observed_at": restore.isoformat(), "source": "verified alarm and receipt",
    }]}))
    data = history.read(as_of=restore)
    incident, = data.incidents
    assert incident.occurred_at == onset and incident.observed_at == receipt
    assert data.exposures[0].end == onset + timedelta(microseconds=1)
    assert [window.normalized_score for window in data.scored] == [0.2]


def test_remote_worker_exit_counts_the_verified_root_node_once(tmp_path):
    labels = tmp_path / "labels.json"
    history = risk.RiskHistory(settings(tmp_path, incident_labels_path=str(labels)))
    onset = _START + timedelta(hours=1)
    detected = onset + timedelta(seconds=3)
    restored = detected + timedelta(seconds=15)
    for node in ("detector", "faulty"):
        history.record_progress("multi", 0, node, ns(_START), ns(onset), 8)
    history.record_failure("multi", 0, "detector", ns(detected))
    history.record_restore("multi", 0, loaded_step=6, previous_step=8, observed_ns=ns(restored))
    labels.write_text(json.dumps({"version": 1, "experiment": False, "labels": [{
        "incident_id": history.incident_id("multi", 0), "node": "faulty", "independent_node_fault": True,
        "occurred_at": onset.isoformat(), "observed_at": restored.isoformat(), "source": "verified remote root",
    }]}))
    data = history.read(as_of=restored)
    assert not data.unknown_incidents
    incident, = data.incidents
    assert incident.node == "faulty" and incident.observed_at == detected


def test_experiments_do_not_pollute_production_history(tmp_path):
    cfg = settings(tmp_path)
    production = risk.RiskHistory(cfg)
    experiment = risk.RiskHistory(replace(cfg, experiment=True))
    later = _START + timedelta(hours=1)
    experiment.record_progress("trial", 0, "experiment-node", ns(_START), ns(later), 5)
    experiment.record_failure("trial", 0, "experiment-node", ns(later))
    assert not production.read(as_of=later).exposures
    assert not production.read(as_of=later).unknown_incidents
    assert len(experiment.read(as_of=later).unknown_incidents) == 1


def test_failed_restart_and_same_step_restore_have_different_rollback_status(tmp_path):
    history = risk.RiskHistory(settings(tmp_path))
    later = _START + timedelta(hours=1)
    for run, previous in (("confirmed-no-rewind", 4), ("no-prior-progress", None)):
        history.record_failure(run, 0, "node-a", ns(_START))
        history.record_restore(run, 0, loaded_step=4, previous_step=previous, observed_ns=ns(later))
    assert history.read(as_of=later).unknown_incidents == (
        risk.RiskHistory.incident_id("no-prior-progress", 0),
    )


def test_a_verified_shared_terminal_fault_does_not_block_independent_statistics(tmp_path):
    labels = tmp_path / "labels.json"
    history = risk.RiskHistory(settings(tmp_path, incident_labels_path=str(labels)))
    fault = _START + timedelta(hours=1)
    assigned = fault + timedelta(seconds=5)
    history.record_progress("job", 0, "node", ns(_START), ns(fault), 42)
    history.record_failure("job", 0, "node", ns(fault))
    assert history.read(as_of=assigned).unknown_incidents
    labels.write_text(json.dumps({"version": 1, "experiment": False, "labels": [{
        "incident_id": history.incident_id("job", 0), "node": None, "independent_node_fault": False,
        "occurred_at": fault.isoformat(), "observed_at": assigned.isoformat(), "source": "verified rack outage",
    }]}))
    result = history.read(as_of=assigned)
    assert not result.unknown_incidents and not result.incidents
    assert len(result.exposures) == 1


def test_two_slurm_jobs_reusing_a_static_rendezvous_id_keep_distinct_records(tmp_path, monkeypatch):
    history = risk.RiskHistory(settings(tmp_path))
    monkeypatch.delenv("FTCCL_DYNAMIC_RISK_RUN_ID", raising=False)
    monkeypatch.setenv("FTCCL_DYNAMIC_PROFILE_DIR", "/bench/profile")
    monkeypatch.setenv("SLURM_STEP_ID", "12")
    for index in range(2):
        monkeypatch.setenv("SLURM_JOB_ID", str(1000 + index))
        started = _START + timedelta(hours=index)
        end = started + timedelta(hours=1)
        run = risk.history_run_id("shared-static-id")
        history.record_progress(run, 0, "same-node", ns(started), ns(end), 20)
    samples = history.read(as_of=end).exposures
    assert len(samples) == 2
    assert {sample.start for sample in samples} == {_START, _START + timedelta(hours=1)}


def test_latest_training_window_ends_at_last_observed_progress(tmp_path):
    history = risk.RiskHistory(settings(tmp_path))
    one = _START + timedelta(hours=1)
    two = _START + timedelta(hours=2)
    history.record_progress("task", 0, "node-a", ns(_START), ns(one), 5)
    history.record_progress("task", 0, "node-a", ns(_START), ns(two), 10)
    spans = history.read(as_of=two).exposures
    assert len(spans) == 1 and spans[0].end == two
