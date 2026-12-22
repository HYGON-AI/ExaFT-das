# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Prepare and read the isolated phase-seven training experiment."""

import argparse
from datetime import datetime, timedelta, timezone
from itertools import product
import json
from pathlib import Path
import runpy
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage6"))
from cm_trial import publish_blacklist

sys.path.insert(0, str(HERE.parents[2] / "python"))
from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint.controller import ControlConfig
from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint.recovery import write_record
from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint.risk_model import RiskHistory


def prepare(root, *, online_only=False):
    data = json.loads((HERE.parent / "stage5_control.json").read_text())
    data.update(f_min=2, extend_cooldown_steps=1, extend_confirmations=1)
    data["cluster_manager"] = {
        "work_dir": "cm-data", "history_dir": "risk-history", "incident_labels_path": "cause-labels.json",
        "score_scale": 100, "min_node_hours": 0.01, "coverage_confirmed": True, "shared_rollback_per_hour": 0.25,
        "min_calibration_events": 3, "experiment": True, "naive_timezone": "Asia/Shanghai",
    }
    case = root / ("dynamic-stage7-online" if online_only else "dynamic-stage7")
    case.mkdir()
    write_record(case / "controller.json", data)
    if not online_only:
        write_record(case / "faults.json", [dict(generation=0, phase="step", rank=1, step=93, drain_step=2)])


def stamp(value):
    return round(value.timestamp() * 1_000_000_000)


def seed(case, base_rate):
    """Use a labelled controlled cohort to validate fitting without claiming a cluster estimate."""
    config = ControlConfig.read(case / "controller.json").cluster_manager
    assert config.experiment and base_rate > 0
    history = RiskHistory(config)
    start = datetime.now(timezone.utc).replace(microsecond=0) - timedelta(days=2)
    labels = []
    for index, (score, health, hardware) in enumerate(product((0, 1), repeat=3)):
        count = 2**score * 2**health * 3**hardware
        for event in range(count):
            launch = f"stage7-controlled-{index}-{event}"
            node = f"controlled-node-{index}-{event}"
            fault = start + timedelta(hours=1 / (base_rate * count))
            confirmed = fault + timedelta(seconds=1)
            history.record_progress(launch, 0, node, stamp(start), stamp(fault), 12)
            points = {
                "health": {"nhc_abnormal": health},
                "hardware": {"hcu_vram": hardware},
            }
            records = {kind: {"normalized": values, "raw": {"fixture": True},
                              "collected_at": start.isoformat(), "expires_at": confirmed.isoformat()}
                       for kind, values in points.items()}
            history.record_scores(launch, 0, stamp(start), {node: score}, telemetry={node: records})
            history.record_failure(launch, 0, node, stamp(fault))
            history.record_restore(launch, 0, loaded_step=10, previous_step=12, observed_ns=stamp(confirmed))
            labels.append(dict(incident_id=history.incident_id(launch, 0), node=node, independent_node_fault=True,
                               occurred_at=fault.isoformat(), observed_at=confirmed.isoformat(),
                               source="stage7 controlled experiment cohort"))
    # The pooled model includes confirmed runs without telemetry.
    end = start + timedelta(hours=28 / base_rate)
    history.record_progress("stage7-controlled-unmonitored", 0, "unmonitored", stamp(start), stamp(end), 12)
    labels_path = Path(config.incident_labels_path).with_suffix(".pending")
    write_record(labels_path, {"version": 1, "experiment": True, "labels": labels})


def wait_for(case, state, timeout):
    conditions = {
        "fallback": lambda row, info, nodes: info.get("reason") in (
            "insufficient_node_history", "not_enough_hours", "unverified_history"),
        "hardware": lambda row, info, nodes: any(node.get("mode") == "C" for node in nodes.values()),
        "healthy": lambda row, info, nodes: any(node.get("mode") == "D" for node in nodes.values())
                    and all(node.get("score") == 0 for node in nodes.values()),
        "updated": lambda row, info, nodes: any(node.get("mode") == "D" and node.get("score", 0) > 0
                                                for node in nodes.values() if node.get("score") is not None),
    }
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for path in (case / "profile/controller").glob("*.g0.r0.jsonl"):
            with path.open() as stream:
                for line in stream:
                    if not line.endswith("\n"):
                        continue
                    row = json.loads(line)
                    inputs = row.get("inputs") or {}
                    info = inputs.get("risk_selection", {})
                    if (row["event"] == "decision" and inputs.get("cost_status") in ("ok", "no_feasible_interval")
                            and conditions[state](row, info, info.get("nodes", {}))):
                        write_record(case / f"online-{state}.json", row)
                        print(f"{state}: step={row['step']} rate={inputs['risk']['rate']} interval={row['plan']['interval']}")
                        return
        if (case / "training-exited").exists():
            break
        time.sleep(0.1)
    raise RuntimeError(f"Training exited or timed out before the {state} decision")


def verify(case):
    rows = {name: json.loads((case / f"online-{name}.json").read_text())
            for name in ("fallback", "hardware", "healthy", "updated")}
    ordered = [row["step"] for row in rows.values()]
    assert ordered == sorted(set(ordered)), ordered
    before, after = (rows[name]["inputs"]["risk"]["rate"] for name in ("healthy", "updated"))
    result = json.loads((case / "result.json").read_text())
    assert result["status"] == "PASS"
    precision = "not_run"
    if (case / "faults.json").exists():
        comparison = json.loads((case / "comparison.json").read_text())
        assert comparison["status"] == "PASS"
        precision = "PASS"
    source_files = sorted((case / "profile/controller").glob("*.g0.r*.jsonl"))
    plans = []
    first_rank_rows = []
    for source in source_files:
        trace = [json.loads(line) for line in source.read_text().splitlines()]
        plans.append([(row["event"], row["step"], row["plan"]) for row in trace if "plan" in row])
        if source.name.endswith(".r0.jsonl"):
            first_rank_rows = trace
    assert len(plans) == result["world"] and all(plan == plans[0] for plan in plans)
    changes = [row for row in first_rank_rows if row["event"] == "decision" and row["step"] >= rows["updated"]["step"]
               and row["inputs"].get("risk", {}).get("rate", 0) > before and row["plan"] != row["previous"]]
    report = {"training_recovery_precision": precision, "rank_consistency": "PASS", "experiment": True,
              "risk_increase": after > before, "interval_changes_after_update": changes, "observed_steps": ordered,
              "training_nodes": result["hosts"], "checkpoint_cleanup": not (case / "checkpoints").exists()}
    write_record(case / "stage7-result.json", report)
    assert report["risk_increase"] and changes and report["checkpoint_cleanup"], report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    setup = actions.add_parser("prepare")
    setup.add_argument("run", type=Path)
    setup.add_argument("--online-only", action="store_true")
    history = actions.add_parser("seed")
    history.add_argument("case", type=Path)
    history.add_argument("--base-rate", type=float, default=175)
    watch = actions.add_parser("wait")
    watch.add_argument("case", type=Path)
    watch.add_argument("state", choices=("fallback", "hardware", "healthy", "updated"))
    watch.add_argument("--timeout", type=float, default=420)
    actions.add_parser("verify").add_argument("case", type=Path)
    scores = actions.add_parser("scores")
    scores.add_argument("case", type=Path)
    scores.add_argument("producer", type=Path)
    scores.add_argument("nodes", nargs="+")
    scores.add_argument("--fault-node")
    args = cli.parse_args()
    if args.action == "prepare":
        prepare(args.run, online_only=args.online_only)
    elif args.action == "seed":
        seed(args.case, args.base_rate)
    elif args.action == "wait":
        wait_for(args.case, args.state, args.timeout)
    elif args.action == "verify":
        verify(args.case)
    else:
        config = ControlConfig.read(args.case / "controller.json").cluster_manager
        assert config.experiment
        publish_blacklist(runpy.run_path(str(args.producer)), Path(config.blacklist_path), args.nodes,
                          fault_node=args.fault_node)


if __name__ == "__main__":
    main()
