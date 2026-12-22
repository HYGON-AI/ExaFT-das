# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Publish isolated experimental CM updates while the Bridge run is active."""

import argparse
from datetime import datetime, timezone
from math import isclose
import json
from pathlib import Path
import runpy
import sys
import time


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.endswith("\n")]


def boundary(root, predicate, deadline):
    log = root / "profile/controller"
    while time.monotonic() < deadline:
        for path in log.glob("*.g0.r0.jsonl"):
            for row in rows(path):
                if row["event"] == "decision" and predicate(row):
                    return row
        if (root / "stage6-training-exited").exists():
            break
        time.sleep(0.025)
    raise RuntimeError("Training exited or timed out before the expected CM decision")


def from_experiment(row):
    return (row["inputs"].get("risk", {}).get("source") == "cluster_manager_experiment"
            and row["inputs"].get("cost_status") in ("ok", "no_feasible_interval"))


def seed_history(config, history, write_record, *, exposure_hours=2):
    """Give the functional trial an explicitly labeled, independent rollback."""
    now = time.time_ns()
    hour = 3_600_000_000_000
    run, host = "controlled-history", "fixture-node"
    fault_ns = now - hour
    history.record_progress(run, 0, host, fault_ns - round(exposure_hours * hour), fault_ns, 12)
    history.record_failure(run, 0, host, fault_ns)
    restored_ns = fault_ns + 1_000_000_000
    history.record_restore(run, 0, loaded_step=10, previous_step=12, observed_ns=restored_ns)
    labels = Path(config.incident_labels_path)
    labels.parent.mkdir(parents=True, exist_ok=True)
    write_record(labels, {"version": 1, "experiment": True, "labels": [{
        "incident_id": history.incident_id(run, 0), "node": host, "independent_node_fault": True,
        "occurred_at": datetime.fromtimestamp(fault_ns / 1e9, timezone.utc).isoformat(),
        "observed_at": datetime.fromtimestamp(restored_ns / 1e9, timezone.utc).isoformat(),
        "source": "stage6 controlled historical fixture",
    }]})


def publish_blacklist(producer, blacklist, nodes, *, fault_node=None):
    settings = producer["BlacklistConfig"](persistence_path=str(blacklist),
                                           persistence_backup_path=str(blacklist) + ".bak")
    publisher = producer["PersistenceManager"](settings)
    entries = {name: producer["NodeRecord"](name) for name in nodes}
    if fault_node is not None:
        fault_type = producer["FaultType"].HCU
        node = entries[fault_node]
        node.add_fault(producer["FaultRecord"](fault_type, datetime.now(), description="stage6 controlled CM update",
                                              error_code="43", HCU_id=0, base_score=settings.weight(fault_type)))
        node.update_fault_score(producer["ScoringEngine"](settings).compute_score(node))
    if not publisher.save(entries):
        raise RuntimeError("Cluster Manager could not persist the experimental blacklist")


def publish_sequence(root, producer_path, controller, history, write_record):
    seed_history(controller.cluster_manager, history, write_record)
    producer = runpy.run_path(str(producer_path))
    blacklist = Path(controller.cluster_manager.blacklist_path)
    deadline = time.monotonic() + 600
    first = boundary(root, lambda row: row["plan"] != row["previous"] and
                     row["inputs"].get("risk_selection", {}).get("reason") == "missing_blacklist", deadline)
    names = sorted(first["inputs"]["risk_selection"]["nodes"])
    assert names, first
    publish_blacklist(producer, blacklist, names)
    base = boundary(root, lambda row: from_experiment(row) and
                    row["inputs"]["risk_selection"]["nodes"][names[0]]["score"] == 0, deadline)

    publish_blacklist(producer, blacklist, names, fault_node=names[0])
    updated = boundary(root, lambda row: from_experiment(row) and
                       row["inputs"]["risk_selection"]["nodes"][names[0]]["score"] > 0, deadline)
    old_rate, new_rate = (row["inputs"]["risk"]["rate"] for row in (base, updated))
    assert new_rate > old_rate and updated["step"] > base["step"], (base, updated)
    write_record(root / "cm-online-evidence.json", {
        "experiment": True, "serializer": "Cluster Manager PersistenceManager.save",
        "missing_file_decision": first, "initial_cm_decision": base, "updated_cm_decision": updated,
    })


def verify(root):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from verify_stage5 import controls

    online = read(root / "cm-online-evidence.json")
    baseline = read(root / "result.json")
    comparison = read(root / "comparison.json")
    assert online["experiment"] and baseline["status"] == comparison["status"] == "PASS"
    recovery, = baseline["recovery"]
    source = recovery["resume"]["step"]
    restores = [(path, read(path)) for path in (root / "risk-history/experiment").glob("*/restore.g0.json")]
    (restore_path, rewind), = [(path, row) for path, row in restores if row["run"] != "controlled-history"]
    assert rewind["loaded_step"] == source and rewind["previous_step"] > source, rewind
    for generation in (0, 1):
        assert list(restore_path.parent.glob(f"progress.g{generation}.*.json")), generation
        rank_plans = {
            rank: [(row["event"], row["step"], row["plan"]) for row in trace if "plan" in row]
            for rank, trace in controls(root, generation, baseline["world"]).items()
        }
        assert rank_plans and all(trace == rank_plans[0] for trace in rank_plans.values()), rank_plans
    assert not (root / "risk-history/production").exists()
    updated = online["updated_cm_decision"]["inputs"]["risk_selection"]
    initial = online["initial_cm_decision"]["inputs"]["risk_selection"]
    assert updated["base"]["events"] == initial["base"]["events"] == 1
    assert isclose(updated["shared_rollback_per_hour"], initial["shared_rollback_per_hour"])
    result = dict(status="PASS", experiment=True, rewind=rewind, initial=initial, updated=updated)
    (root / "stage6-result.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("publish", "verify"))
    parser.add_argument("case", type=Path)
    parser.add_argument("--producer", type=Path, default=Path("/bench/cm-producer.py"))
    args = parser.parse_args()
    if args.action == "verify":
        verify(args.case)
        return
    sys.path.insert(0, "/workspace/FTCCL-main/ftccl_midware_dcu/python")
    from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint.controller import ControlConfig
    from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint.recovery import write_record
    from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint.risk_model import RiskHistory

    config = ControlConfig.read(args.case / "controller.json")
    assert config.cluster_manager.experiment
    publish_sequence(args.case, args.producer, config, RiskHistory(config.cluster_manager), write_record)


if __name__ == "__main__":
    main()
