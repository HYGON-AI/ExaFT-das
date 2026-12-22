#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Check native serialization and FTCCL readback with controlled input."""

from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def write_capture(base, node, name, value):
    path = base / node / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")
    return path


def main(source):
    directory = Path(__file__).resolve().parent
    sys.path.insert(0, str(directory.parents[2] / "python"))
    from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint.cluster_manager_adapter import ClusterManagerAdapter

    with tempfile.TemporaryDirectory(prefix="stage7-telemetry-fixture-") as temp:
        captures, work_dir = Path(temp) / "captures", Path(temp) / "work"
        for node, result in (("fixture-a", "PASSED"), ("fixture-b", "hcu_lose[HCU3]")):
            write_capture(captures, node, "nhc.txt", f"[CHECK RESULT]: {result}\n")
            write_capture(captures, node, "nhc.exit", "0\n")
        write_capture(captures, "fixture-a", "free.txt", "Mem: 200 70 20 1 110 129\nSwap: 16 2 14\n")
        write_capture(captures, "fixture-b", "free.txt", "Mem: 200 40 20 1 140 149\nSwap: 0 0 0\n")
        power = "Average Graphics Package Power (W)"
        vram, utilization, available = "HCU memory use (%)", "HCU use (%)", "Available memory size (MiB)"
        smi = {"card0": {vram: 90, power: 127, utilization: 42, available: 60000},
               "card1": {vram: 32, power: 103, utilization: 87, available: 64000},
               "system": {"Driver Version": "fixture"}}
        input_file = write_capture(captures, "fixture-a", "hy-smi.txt", json.dumps(smi, indent=2))
        write_capture(captures, "fixture-b", "hy-smi.txt", "{broken")
        write_capture(captures, "fixture-b", "scontrol.txt", "NodeName=fixture-b State=ALLOCATED\n")
        write_capture(captures, "fixture-c", "nhc.txt", "[CHECK RESULT]: PASSED\n")
        write_capture(captures, "fixture-d", "nhc.txt", "[CHECK RESULT]: PASSED\n")
        write_capture(captures, "fixture-d", "nhc.exit", "1\n")

        result = subprocess.run(
            [sys.executable, directory / "publish_cluster_telemetry.py", "--cm-source", source,
             "--captures", captures, "--work-dir", work_dir, "--controlled-fixture"],
            env=dict(os.environ, TZ="UTC"), check=True, text=True, stdout=subprocess.PIPE,
        )
        evidence = json.loads(result.stdout)
        assert evidence["origin"] == "controlled_fixture"
        assert evidence["inputs"]["fixture-a"]["files"]["hy-smi.txt"]["sha256"] == hashlib.sha256(
            input_file.read_bytes()).hexdigest()
        workspace = work_dir / "workspace"
        adapter = ClusterManagerAdapter(None, None, naive_timezone="UTC",
                                        hw_summary=workspace / "hw_summary.json",
                                        hw_detail=workspace / "hw_detail", node_status=workspace / "node_status.json")
        sample = adapter.read(("fixture-a", "fixture-b", "fixture-c", "fixture-d"),
                              as_of=datetime.now(timezone.utc) + timedelta(seconds=2))
        assert sample.summary_status == "ok" and sample.health_status == "ok"
        assert set(sample.hardware["fixture-a"].raw["hcu"]) == {"card0", "card1"}
        assert sample.hardware["fixture-a"].normalized == {
            "hcu_vram": 0.9, "hcu_utilization": 0.87, "cpu_memory": 0.35, "swap": 0.125,
        }
        assert sample.hardware["fixture-b"].normalized == {"cpu_memory": 0.2}
        assert {node: status.normalized["nhc_abnormal"] for node, status in sample.health.items()} == {
            "fixture-a": 0.0, "fixture-b": 1.0,
        }
    print("STAGE7_NATIVE_TELEMETRY_FIXTURE_PASS")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {sys.argv[0]} CM_SOURCE")
    main(Path(sys.argv[1]))
