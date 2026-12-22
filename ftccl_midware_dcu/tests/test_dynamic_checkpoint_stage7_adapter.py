# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Verify the Cluster Manager hardware and NHC producer formats."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint import cluster_manager_adapter as cm


NOW = datetime(2026, 12, 10, 4, tzinfo=timezone.utc)
LOCAL = "2026-12-10 12:00:00"


def emit_detail(root, directory_node, stamp, **overrides):
    directory = root / "hw_detail" / directory_node
    directory.mkdir(parents=True, exist_ok=True)
    row = dict(node=directory_node, timestamp=stamp, hcu={
        "card0": {"vram": 90, "power": 127, "use": 42, "available": 1000},
        "card1": {"vram": 35, "power": 110, "use": 86, "available": 60000},
    }, mem={"Mem": {"total": 200, "used": 70}, "Swap": {"total": 16, "used": 2}}, node_info={})
    filename = stamp.replace(" ", "_").replace(":", "-") + ".json"
    (directory / filename).write_text(json.dumps(row | overrides))


def adapter(root):
    return cm.ClusterManagerAdapter(
        root / "blacklist.json", None, naive_timezone="Asia/Shanghai",
        hw_summary=root / "hw_summary.json", hw_detail=root / "hw_detail",
        node_status=root / "node_status.json", max_hardware_age_seconds=300, max_health_age_seconds=180,
    )


def test_native_units_and_per_node_health_on_same_second(tmp_path):
    emit_detail(tmp_path, "a", LOCAL)
    (tmp_path / "hw_summary.json").write_text(json.dumps({LOCAL: {"timestamp": LOCAL,
        "summary": {"avg_hcu_vram_usage": 44}, "alerts": {}, "detail_file": "2026-12-10_12-00-00.json"}}) + "\n")
    status = tmp_path / "node_status.json"
    with status.open("w") as stream:
        for node, state in (("a", "normal"), ("b", "abnormal")):
            print(json.dumps({LOCAL: {node: {"timestamp": LOCAL, "status": state, "source": "periodic_nhc"}}}), file=stream)
    result = adapter(tmp_path).read(("a", "b", "unknown"), as_of=NOW)
    assert result.blacklist_status == "missing"
    assert result.summary_status == result.health_status == "ok"
    assert result.hardware_summary["summary"]["avg_hcu_vram_usage"] == 44
    assert result.hardware_status == {"a": "ok", "b": "missing", "unknown": "missing"}
    sample = result.hardware["a"]
    assert sample.collected_at == NOW
    assert sample.normalized == {"hcu_vram": 0.9, "cpu_memory": 0.35, "swap": 0.125, "hcu_utilization": 0.86}
    assert sample.raw["hcu"]["card0"]["power"] == 127
    assert result.health["a"].normalized == {"nhc_abnormal": 0.0}
    assert result.health["b"].normalized == {"nhc_abnormal": 1.0}
    assert "unknown" not in result.health and "b" not in result.hardware


def test_partial_bad_and_future_rows_do_not_mask_latest_valid_samples(tmp_path):
    emit_detail(tmp_path, "a", LOCAL, mem={"Mem": {"total": 200, "used": 70}, "Swap": {"total": 0, "used": 0}})
    emit_detail(tmp_path, "a", "2026-12-10 12:00:11", node="another")
    emit_detail(tmp_path, "a", "2026-12-10 12:00:12")
    (tmp_path / "hw_detail/a/2026-12-10_12-00-10.json").write_text("{broken")
    (tmp_path / "hw_summary.json").write_text("{broken")
    node_status = tmp_path / "node_status.json"
    node_status.write_text(json.dumps({str(NOW.timestamp()): {"a": {"timestamp": NOW.timestamp(),
        "status": "normal", "source": "cross_check"}}}) + "\n{incomplete")
    reader = adapter(tmp_path)
    sample = reader.read(("a",), as_of=NOW + timedelta(seconds=11))
    assert sample.summary_status == "invalid" and sample.health_status == "ok"
    assert sample.hardware["a"].collected_at == sample.health["a"].collected_at == NOW
    assert "swap" not in sample.hardware["a"].normalized
    assert sample.hardware["a"].raw["mem"]["Swap"]["total"] == 0
    later = reader.read(("a",), as_of=NOW + timedelta(minutes=6))
    assert later.hardware_status == {"a": "stale"}
    assert not later.health["a"].usable_at(NOW + timedelta(minutes=6))


def test_native_zero_placeholders_do_not_turn_absent_card_reads_into_measurements(tmp_path):
    placeholder = {"vram": 0, "use": 0, "power": 0, "available": 0}
    emit_detail(tmp_path, "a", LOCAL, hcu={"card0": placeholder, "system": placeholder})
    emit_detail(tmp_path, "b", LOCAL, hcu={"card0": placeholder | {"available": 65000}})
    result = adapter(tmp_path).read(("a", "b"), as_of=NOW)
    assert "hcu_vram" not in result.hardware["a"].normalized
    assert result.hardware["b"].normalized["hcu_vram"] == 0.0


def test_monitor_workspace_paths_and_ttls_are_explicit(tmp_path):
    from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint.risk_model import ClusterRiskConfig

    configured = ClusterRiskConfig.read(dict(history_dir="history", score_scale=100, min_node_hours=1,
                                             work_dir="cm/install", hw_detail_dir="override"), tmp_path)
    assert configured.hw_summary_path == str(tmp_path / "cm/install/workspace/hw_summary.json")
    assert configured.node_status_path == str(tmp_path / "cm/install/workspace/node_status.json")
    assert configured.hw_detail_dir == str(tmp_path / "override")
    with pytest.raises(ValueError, match="max_hardware_age_seconds"):
        ClusterRiskConfig.read(dict(history_dir="history", score_scale=100, min_node_hours=1,
                                    max_hardware_age_seconds=0), tmp_path)
