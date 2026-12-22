# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Exercise stage-six data sources through the existing Controller and solver."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shutil
import sys
from threading import Event
import time
from types import SimpleNamespace

import pytest

_MIDDLEWARE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_MIDDLEWARE / "python"))
from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint import controller as control
from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint import profiler
from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint import recovery, risk_model as risk
from test_dynamic_checkpoint_controller import settings
from test_dynamic_checkpoint_cost_model import captured_events


_SAMPLES = _MIDDLEWARE / "experiments/dynamic_checkpoint/stage6/samples"
_NOW = datetime(2026, 12, 10, 4, tzinfo=timezone.utc)
_NOW_NS = int(_NOW.timestamp()) * 1_000_000_000


def configuration(tmp_path, **extra):
    values = {"history_dir": str(tmp_path / "history"), "score_scale": 6.0, "min_node_hours": 1.0,
              "blacklist_path": str(tmp_path / "blacklist.json"), "naive_timezone": "Asia/Shanghai",
              "shared_rollback_per_hour": 0.04, "coverage_confirmed": True, "experiment": True}
    return risk.ClusterRiskConfig(**(values | extra))


def test_resolves_real_cm_environment_and_allows_missing_old_risk(tmp_path, monkeypatch):
    from dataclasses import asdict

    monkeypatch.setenv("BLACKLIST_PERSISTENCE_PATH", "independent/blacklist.json")
    overrides = asdict(settings(rollback_rate_per_hour=None, risk_file="old.json"))
    overrides["risk_file"] = None
    overrides["cluster_manager"] = {"history_dir": "history", "work_dir": "cm", "score_scale": 100, "min_node_hours": 1}
    path = tmp_path / "controller.json"
    path.write_text(json.dumps(overrides))
    config = control.ControlConfig.read(path)
    assert config.cluster_manager.blacklist_path == str(tmp_path / "cm/independent/blacklist.json")
    assert config.cluster_manager.node_snapshots_path == str(tmp_path / "cm/workspace/node_snapshots.json")
    assert control.read_risk(config, _NOW_NS) is None


def test_controller_reevaluates_with_json_that_appears_after_training_starts(tmp_path):
    cm = configuration(tmp_path)
    cfg = settings(cluster_manager=cm, rollback_rate_per_hour=0.08)
    bridge = control.BridgeControl(cfg, tmp_path)
    bridge.controller = control.Controller(cfg, initial_interval=2, start_step=3)
    bridge.world = 1
    events = []
    for event in captured_events():
        events.append(event | {"host": "container-host", "wall_ns": event["wall_ns"] + _NOW_NS - 4_000_000_000})
    events.append(events[0] | {"event": "started", "risk_node": "dcu-a", "wall_ns": _NOW_NS})
    bridge.reader = SimpleNamespace(read=lambda: events)
    bridge.risk_source = risk.RuntimeClusterRisk(cm, "current-training", 0, max_age_seconds=30)
    history = risk.RiskHistory(cm)
    history.record_progress("historical-healthy", 0, "dcu-a",
                            _NOW_NS - 7_200_000_000_000, _NOW_NS - 1_000_000_000, 10)

    def await_reason(reason):
        until = time.monotonic() + 2
        while time.monotonic() < until:
            _, fields = bridge._evaluate(4, _NOW_NS)
            if fields.get("risk_selection", {}).get("reason") == reason:
                return fields
            time.sleep(0.005)
        pytest.fail(f"Risk selection never reached {reason}: {fields}")

    try:
        fallback = await_reason("missing_blacklist")
        assert fallback["risk"]["rate"] == 0.08
        assert fallback["cost_status"] in ("ok", "no_feasible_interval")
        shutil.copyfile(_SAMPLES / "blacklist.json", cm.blacklist_path)
        enhanced = await_reason("base_nodes")
        assert enhanced["risk"]["rate"] == 0.04
        assert enhanced["risk_selection"]["nodes"]["dcu-a"]["score"] == 6.0
        assert enhanced["cost_status"] in ("ok", "no_feasible_interval")
        Path(cm.blacklist_path).write_text("{")
        assert await_reason("blacklist_unavailable")["risk"]["rate"] == 0.08
    finally:
        bridge.risk_source.close()


def test_a_slow_cm_file_does_not_block_the_control_boundary(tmp_path):
    source = risk.RuntimeClusterRisk(configuration(tmp_path), "training", 0, max_age_seconds=5)
    entered, release = Event(), Event()
    native_read = source.adapter.read

    def blocking_read(*args, **kwargs):
        entered.set()
        release.wait(3)
        return native_read(*args, **kwargs)

    source.adapter.read = blocking_read
    prior = risk.explicit_task_rate(0.1, scope="task_rollback")
    try:
        assert source.poll(prior, ("dcu-a",), _NOW_NS)[0] is prior
        assert entered.wait(1)
        started = time.monotonic()
        estimate, detail = source.poll(prior, ("dcu-a",), _NOW_NS + 1000)
        assert time.monotonic() - started < 0.2
        assert estimate is prior and detail["reason"] == "cluster_manager_pending"
    finally:
        release.set()
        source.close()


def test_score_availability_uses_actual_read_time_and_sparse_evaluations_keep_valid_cm(tmp_path, monkeypatch):
    cm = configuration(tmp_path)
    shutil.copyfile(_SAMPLES / "blacklist.json", cm.blacklist_path)
    source = risk.RuntimeClusterRisk(cm, "training", 0, max_age_seconds=5)
    entered, release = Event(), Event()
    read = source.adapter.read
    writes = []
    ready_ns = _NOW_NS + 2_000_000_000
    monkeypatch.setattr(risk.time, "time_ns", lambda: ready_ns)
    source.history.record_scores = lambda run, generation, timestamp, scores: writes.append((timestamp, scores))
    source.history.record_progress("historical-healthy", 0, "dcu-a",
                                   _NOW_NS - 7_200_000_000_000, _NOW_NS - 1_000_000_000, 10)
    fallback = risk.explicit_task_rate(0.08, scope="task_rollback")

    def blocking_read(*args, **kwargs):
        entered.set()
        release.wait(2)
        return read(*args, **kwargs)

    try:
        source.poll(fallback, ("dcu-a",), _NOW_NS)
        deadline = time.monotonic() + 2
        while source.ready is None and time.monotonic() < deadline:
            time.sleep(0.005)
        assert writes == [(ready_ns, {"dcu-a": 1.0})]
        source.adapter.read = blocking_read
        later = _NOW_NS + 10_000_000_000
        assert source.poll(fallback, ("dcu-a",), later)[0].rate == 0.04
        assert entered.wait(1)
        estimate, detail = source.poll(fallback, ("dcu-a",), later + 6_000_000_000)
        assert estimate is fallback and detail["reason"] == "cluster_manager_refresh_stalled"
    finally:
        release.set()
        source.close()


def test_slow_history_writes_coalesce_without_waiting_in_trainer():
    entered, release = Event(), Event()
    saved = []

    def write(*progress):
        step = progress[-1]
        saved.append(step)
        if step == 1:
            entered.set()
            assert release.wait(3)

    writer = profiler._ExposureWriter(write)
    try:
        writer.submit((1, 2, 1))
        assert entered.wait(1)
        writer.submit((1, 3, 2))
        writer.submit((1, 4, 3))
        assert saved == [1]
    finally:
        release.set()
        writer.close()
    assert saved == [1, 3]


def test_existing_native_restart_receipts_record_a_verified_rewind(tmp_path):
    from hashlib import sha256

    cm = configuration(tmp_path)
    history = risk.RiskHistory(cm)
    root = tmp_path / "restart"
    root.mkdir()
    run = "torchrun-case"
    host = "dcu-a"
    failed = {"host": host, "wall_ns": _NOW_NS - 1_000_000_000,
              "failed_ranks": [1], "exit_statuses": {"1": -9}, "source": "torchrun-worker-exit"}
    (root / "fault.0.0.json").write_text(json.dumps(failed))
    (root / "restart.1.json").write_text(json.dumps({"step": 4, "world_size": 2, "faults": ["fault.0.0.json"]}))
    launch = sha256(run.encode()).hexdigest()[:16]
    for rank, step in enumerate((7, 6)):
        (tmp_path / f"{launch}.g0.r{rank}.123.trainer.jsonl").write_text(
            json.dumps({"event": "step", "run": run, "generation": 0, "rank": rank, "step": step,
                        "wall_ns": _NOW_NS - 2_000_000_000}) + "\n{"
        )
    recovery.record_confirmed_restore(history, root, tmp_path, run, 1, loaded_step=4, world=2)
    records = list((Path(cm.history_dir) / "experiment").rglob("restore.g0.json"))
    assert len(records) == 1
    restored = json.loads(records[0].read_text())
    assert restored["previous_step"] == 6 and restored["loaded_step"] == 4
    assert history.read(as_of=_NOW + timedelta(days=1)).unknown_incidents == (
        history.incident_id(risk.history_run_id(run), 0),
    )
