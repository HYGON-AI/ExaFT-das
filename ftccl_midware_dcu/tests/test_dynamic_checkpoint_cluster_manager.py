# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Read the Cluster Manager wire formats without importing its runtime."""

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import sys

_MIDDLEWARE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_MIDDLEWARE / "python"))
from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint import cluster_manager_adapter as cm


_SAMPLES = _MIDDLEWARE / "experiments/dynamic_checkpoint/stage6/samples"
_NOW = datetime(2026, 12, 10, 4, tzinfo=timezone.utc)


def files(tmp_path):
    blacklist = tmp_path / "blacklist.json"
    snapshots = tmp_path / "node_snapshots.json"
    shutil.copyfile(_SAMPLES / blacklist.name, blacklist)
    shutil.copyfile(_SAMPLES / snapshots.name, snapshots)
    return blacklist, snapshots


def test_reads_producer_shapes_and_does_not_assume_unknown_nodes_are_healthy(tmp_path):
    reader = cm.ClusterManagerAdapter(*files(tmp_path), naive_timezone="Asia/Shanghai")
    view = reader.read(("dcu-a", "dcu-b", "healthy", "unknown"), as_of=_NOW)

    assert view.blacklist_status == view.snapshots_status == "ok"
    assert view.last_updated == _NOW
    assert view.nodes["dcu-a"].persisted_score == view.nodes["dcu-a"].score == 6.0
    fault, = view.nodes["dcu-a"].faults
    assert (fault.fault_type, fault.error_code, fault.hcu_id, fault.base_score, fault.uptime_penalty) == (
        1, "link_sample", 0, 10, 2,
    )
    assert fault.timestamp == _NOW - timedelta(hours=72)
    assert view.nodes["dcu-b"].status == view.nodes["healthy"].status == "no_fault_record"
    assert view.nodes["dcu-b"].score == 0 and view.nodes["healthy"].score is None
    assert view.nodes["unknown"].status == "missing_node"
    assert "foreign" not in view.nodes
    assert view.snapshots[0].running_nodes == ("dcu-a", "dcu-b", "healthy")
    assert view.snapshots[0].last_iter == 10


def test_cached_blacklist_keeps_decaying_and_uses_same_records(tmp_path):
    reader = cm.ClusterManagerAdapter(*files(tmp_path), naive_timezone="Asia/Shanghai")
    initial = reader.read(("dcu-a",), as_of=_NOW)
    later = reader.read(("dcu-a",), as_of=_NOW + timedelta(hours=72))

    assert later.blacklist_status == "ok"
    assert later.last_updated == _NOW
    assert later.nodes["dcu-a"].faults is initial.nodes["dcu-a"].faults
    assert later.nodes["dcu-a"].score == 3.0


def test_late_file_duplicate_removal_and_bad_json_do_not_reuse_stale_scores(tmp_path):
    blacklist = tmp_path / "blacklist.json"
    reader = cm.ClusterManagerAdapter(blacklist, None, naive_timezone="Asia/Shanghai")
    assert reader.read(("dcu-a",), as_of=_NOW).blacklist_status == "missing"

    raw = json.loads((_SAMPLES / blacklist.name).read_text())
    faults = raw["blacklist"]["dcu-a"]["fault_records"]
    faults.append(faults[0])
    blacklist.write_text(json.dumps(raw))
    duplicate = reader.read(("dcu-a",), as_of=_NOW).nodes["dcu-a"]
    assert len(duplicate.faults) == 1 and duplicate.score == 6

    faults.clear()
    raw["blacklist"]["dcu-a"]["fault_score"] = 0
    replacement = blacklist.with_suffix(".next")
    replacement.write_text(json.dumps(raw))
    os.replace(replacement, blacklist)
    cleared = reader.read(("dcu-a",), as_of=_NOW).nodes["dcu-a"]
    assert cleared.status == "no_fault_record" and cleared.score == 0
    raw["blacklist"]["dcu-a"]["fault_records"] = {}
    blacklist.write_text(json.dumps(raw))
    assert reader.read(("dcu-a",), as_of=_NOW).nodes["dcu-a"].status == "invalid_node"

    del raw["blacklist"]["dcu-a"]
    blacklist.write_text(json.dumps(raw))
    assert reader.read(("dcu-a",), as_of=_NOW).nodes["dcu-a"].status == "missing_node"
    blacklist.write_text("{")
    unreadable_data = reader.read(("dcu-a",), as_of=_NOW)
    assert unreadable_data.blacklist_status == "invalid"
    assert unreadable_data.nodes["dcu-a"].score is None


def test_blacklist_read_error_and_snapshot_in_progress_are_independent(tmp_path):
    blacklist, snapshots = files(tmp_path)
    old = snapshots.read_text()
    snapshots.write_text(old + '{"continued"')
    blacklist.unlink()
    blacklist.mkdir()
    reader = cm.ClusterManagerAdapter(blacklist, snapshots, naive_timezone="Asia/Shanghai")
    view = reader.read(("healthy",), as_of=_NOW)
    assert view.blacklist_status == "unreadable"
    assert view.snapshots_status == "ok"
    assert view.snapshots[0].running_nodes[-1] == "healthy"
    assert view.nodes["healthy"].score is None


def test_rejects_naive_and_future_timestamps_without_guessing(tmp_path):
    blacklist, snapshots = files(tmp_path)
    unknown_clock = cm.ClusterManagerAdapter(blacklist, snapshots, naive_timezone=None)
    later = cm.ClusterManagerAdapter(blacklist, snapshots, naive_timezone="Asia/Shanghai")
    assert unknown_clock.read(("dcu-a",), as_of=_NOW).blacklist_status == "invalid"
    assert later.read(("dcu-a",), as_of=_NOW - timedelta(seconds=1)).blacklist_status == "future_timestamp"
