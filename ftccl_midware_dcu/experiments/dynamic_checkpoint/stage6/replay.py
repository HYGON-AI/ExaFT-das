# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Replay a measured HCU profile with controlled data from the native CM serializer."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy
import sys
import time
from types import SimpleNamespace

from cm_trial import publish_blacklist, rows, seed_history

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python"))
from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint.controller import BridgeControl, ControlConfig, Controller
from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint.profiler import read_events
from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint.recovery import write_record
from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint.risk_model import ClusterRiskConfig, RuntimeClusterRisk


def replay(profile, producer, output):
    output.mkdir(parents=True, exist_ok=False)
    reference = next((profile / "controller").glob("*.g0.r0.jsonl"))
    sample = next(row for row in rows(reference) if row["event"] == "decision" and row["step"] == 12
                  and row["inputs"].get("profiler"))
    step, durable = sample["step"], sample["inputs"]["durable_step"]
    offset = time.time_ns() - sample["decided_ns"]
    events = [dict(row, wall_ns=row["wall_ns"] + offset) for row in read_events(profile)
              if row["wall_ns"] <= sample["decided_ns"]]
    nodes = sorted({row["host"] for row in events})
    blacklist = output / "blacklist.json"
    cm = ClusterRiskConfig(
        history_dir=str(output / "history"), blacklist_path=str(blacklist),
        incident_labels_path=str(output / "cause-labels.json"), naive_timezone="UTC",
        score_scale=100, min_node_hours=0.005, coverage_confirmed=True, shared_rollback_per_hour=0.25,
        experiment=True, experimental_score_beta=math.log(4),
    )
    cfg = replace(ControlConfig.read(Path(__file__).resolve().parents[1] / "stage5_control.json"),
                  cluster_manager=cm)
    ctl = BridgeControl(cfg, output)
    ctl.rank, ctl.world = 0, len({row["rank"] for row in events})
    ctl.reader = SimpleNamespace(rows=events, read=lambda: events)
    ctl.log = output / "decisions.jsonl"
    ctl.controller = Controller(cfg, initial_interval=2, start_step=durable)
    native = runpy.run_path(str(producer))

    def observe(predicate):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            ctl.boundary(step)
            row = rows(ctl.log)[-1]
            if row["inputs"].get("cost_status") == "ok" and predicate(row["inputs"]["risk_selection"], row):
                return row
            time.sleep(0.02)
        raise RuntimeError(f"Expected decision was not observed: {row}")

    ctl.risk_source = RuntimeClusterRisk(cm, "stage6-replay", 0, max_age_seconds=30)
    try:
        seed_history(cm, ctl.risk_source.history, write_record, exposure_hours=1 / 125)
        missing = observe(lambda info, row: info["reason"] == "missing_blacklist" and row["plan"]["interval"] == 5)
        publish_blacklist(native, blacklist, nodes)
        (output / "blacklist-initial.json").write_bytes(blacklist.read_bytes())
        initial = observe(lambda info, row: info["reason"] == "scored_nodes" and info["nodes"][nodes[0]]["score"] == 0)
        publish_blacklist(native, blacklist, nodes, fault_node=nodes[0])
        (output / "blacklist-updated.json").write_bytes(blacklist.read_bytes())
        updated = observe(lambda info, row: info["reason"] == "scored_nodes" and info["nodes"][nodes[0]]["score"] > 0)
        assert math.isclose(initial["inputs"]["risk"]["rate"], 125.25, rel_tol=1e-6), initial
        assert math.isclose(updated["inputs"]["risk"]["rate"], 500.25, rel_tol=1e-6), updated
        assert updated["plan"]["interval"] < initial["plan"]["interval"], updated
        assert initial["inputs"]["candidate"]["interval_steps"] == initial["plan"]["interval"], initial
        blacklist.write_text("{", encoding="utf-8")
        damaged = observe(lambda info, row: info["reason"] == "blacklist_unavailable")
        assert damaged["inputs"]["risk"]["rate"] == missing["inputs"]["risk"]["rate"] == 0, damaged
    finally:
        ctl.risk_source.close()

    output_record = {
        "status": "PASS", "mode": "offline replay, controlled rates and cause labels; no training launched",
        "source_profile": str(profile), "reference_sha256": sha256(reference.read_bytes()).hexdigest(),
        "cm_serializer": str(producer), "cm_sha256": sha256(producer.read_bytes()).hexdigest(),
        "step": step, "durable_step": durable, "recorded_ranks": ctl.world, "node_names": nodes,
        "wall_time_shift_ns": offset, "missing": missing, "initial": initial, "updated": updated, "damaged": damaged,
    }
    (output / "result.json").write_text(json.dumps(output_record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("producer", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    replay(arguments.profile, arguments.producer, arguments.output)
