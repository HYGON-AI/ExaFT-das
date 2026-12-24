"""Validate an uninterrupted Bridge run with either fixed or dynamic saves."""

import json
import os
from pathlib import Path
import sys

from compare_precision import compare_fingerprints, exact, step_values
from verify_case import MIDDLEWARE_NAMES, checkpoint_fingerprint, checkpoint_inventory

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from exaft_megatron_patch.recovery_strategies.Dynamic_Checkpoint.recovery import read_checkpoint_plan


def items(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.endswith("\n")]


def read(path):
    return json.loads(path.read_text())


def events(root, generation, rank):
    return items(root / f"events.g{generation}.r{rank}.jsonl")


def controls(root, generation, world):
    paths = sorted((root / "profile/controller").glob(f"*.g{generation}.r*.jsonl"))
    by_rank = {int(path.stem.rsplit(".r", 1)[1]): items(path) for path in paths}
    assert not paths or sorted(by_rank) == list(range(world)), by_rank.keys()
    assert len(paths) == len(by_rank), paths
    return by_rank


def restarts(root, world):
    if not (root / "faults.json").exists():
        return []
    directory = root / "control"
    result = []
    for case in read(root / "faults.json"):
        generation = case["generation"]
        injection = read(root / f"injection.g{generation}.json")
        resume = read(directory / f"restart.{generation + 1}.json")
        victim = str(injection["rank"])
        hosts = {events(root, generation, rank)[0]["host"] for rank in range(world)}
        victim_start = events(root, generation, injection["rank"])[0]
        assert injection["phase"] == case["phase"] and injection["rank"] == case["rank"], injection
        if case.get("step") is not None:
            assert injection["step"] == case["step"], injection
        faults = [read(directory / name) for name in resume["faults"]]
        assert any(fault["host"] == victim_start["host"] and fault["pids"].get(victim) == injection["pid"]
                   and fault["exit_statuses"].get(victim) == -9 for fault in faults), (faults, injection)
        step = resume["step"]
        assert step == injection["prior_durable_step"] and resume["world_size"] == world, resume
        stopped = [read(path) for path in sorted(directory.glob(f"stopped.{generation}.*.json"))]
        restarting = [read(path) for path in sorted(directory.glob(f"restarting.{generation + 1}.*.json"))]
        assert {row["host"] for row in stopped} == {row["host"] for row in restarting} == hosts
        assert all(not row["remaining_pids"] for row in stopped), stopped
        assert all(row["source"] == resume for row in restarting), restarting
        if "writer_pid" in injection:
            assert any(injection["writer_pid"] in row["orphan_pids"] and row["host"] == victim_start["host"]
                       for row in stopped), stopped
        # The native checkpoint is loaded before the Controller publishes its recovered plan.
        old = controls(root, resume["generation"], world)[0]
        committed = [row for row in old if row["event"] == "commit" and row["step"] == step]
        assert len(committed) == 1, (step, old)
        rebuilt = controls(root, generation + 1, world)
        loads = {}
        for rank in range(world):
            initial = rebuilt[rank][0]
            assert initial["event"] == "start" and initial["reason"] == "restored", initial
            assert initial["step"] == initial["durable_step"] == step
            assert initial["plan"] == committed[0]["plan"], (initial, committed)
            new = events(root, generation + 1, rank)
            loaded = [row for row in new if row["event"] == "loaded"]
            assert len(loaded) == 1 and loaded[0]["step"] == step, loaded
            loads[rank] = loaded[0]
        assert injection["phase"] == "committed" or step < injection["step"], (step, injection)
        result.append({"injection": injection, "faults": faults, "resume": resume, "stopped": stopped,
                       "restarting": restarting, "restored_plan": committed[0]["plan"], "loads": loads})
    return result


def verify(root, world, end):
    recovery = restarts(root, world)
    generation = len(recovery)
    by_rank = controls(root, generation, world)
    assert bool(by_rank) == bool(os.environ.get("EXAFT_DYNAMIC_CONTROL_CONFIG")), by_rank.keys()
    source = by_rank.get(0, [])
    plan_keys = ("event", "step", "plan")
    reference = [{key: row[key] for key in plan_keys} for row in source]
    changes = [row for row in source if row["event"] == "decision" and row["previous"] != row["plan"]]
    saves = {}
    hosts = set()
    for rank in range(world):
        trace = events(root, generation, rank)
        first = trace[0]
        assert first["world"] == world and first["event"] == "started", first
        assert Path(first["middleware"] or "").name in MIDDLEWARE_NAMES, first
        assert any(Path(path).name in MIDDLEWARE_NAMES for path in first["libraries"]), first
        assert trace[-1]["event"] == "finished", trace[-1]
        hosts.add(first["host"])
        submitted = [row for row in trace if row["event"] == "submitted"]
        committed = [row for row in trace if row["event"] == "committed"]
        steps = [row["step"] for row in submitted]
        assert steps == sorted(set(steps)) and steps[-1] == end, steps
        assert steps == [row["step"] for row in committed], committed
        assert all(row["queue_cpu_shm"] and row["worker_cpu_shm"] and row["pending"] > 0
                   for row in submitted), submitted
        assert all(begin["wall_ns"] < done["wall_ns"] for begin, done in zip(submitted, committed))
        if rank == 0:
            assert [row["tracker"] for row in committed] == steps, committed
        saves[rank] = steps
        if by_rank:
            control = by_rank[rank]
            assert [{key: row[key] for key in plan_keys} for row in control] == reference, (rank, control)
            for action in ("trigger", "commit"):
                assert [row["step"] for row in control if row["event"] == action] == steps, (rank, action)
            plan = control[0]["plan"]
            for row in control[1:]:
                if row["event"] == "decision":
                    assert row["previous"] == plan, row
                    if row["step"] >= plan["next_step"]:
                        assert row["plan"]["next_step"] == plan["next_step"], row
                    plan = row["plan"]
                elif row["event"] == "trigger":
                    assert row["step"] == plan["next_step"] or row["step"] == end, row
                    plan = row["plan"]
    assert len({tuple(steps) for steps in saves.values()}) == 1, saves
    checkpoints = root / "checkpoints"
    assert int((checkpoints / "latest_checkpointed_iteration.txt").read_text()) == end
    directory = checkpoints / f"iter_{end:07d}"
    inventory = checkpoint_inventory(directory)
    fingerprint = checkpoint_fingerprint(directory)
    (root / f"fingerprint.{end}.json").write_text(json.dumps(fingerprint, indent=2) + "\n")
    sidecar = None
    if by_rank:
        sidecar = read_checkpoint_plan(directory)
        assert sidecar["checkpoint_step"] == sidecar["durable_step"] == end, sidecar
        assert sidecar["plan"] == source[-1]["plan"], (sidecar, source[-1])
    if recovery:
        assert read(root / "control/latest-committed.json")["step"] == end
    return {
        "status": "PASS", "world": world, "hosts": sorted(hosts), "saves": saves,
        "decisions": sum(row["event"] == "decision" for row in source), "changes": changes,
        "holds": sorted({row["reason"] for row in source if row["event"] == "decision"}),
        "checkpoint": inventory, "final_plan": sidecar, "recovery": recovery,
    }


def compare(reference, root, world, end):
    comparison = compare_fingerprints(reference, root, end)
    restarts_at = [row["resume"]["step"] for row in read(root / "result.json")["recovery"]]
    losses = {}
    for rank in range(world):
        baseline = step_values(events(reference, 0, rank))
        candidate = {}
        for generation, stop in enumerate([*restarts_at, end]):
            candidate = {step: value for step, value in candidate.items() if step <= stop}
            candidate.update({step: value for step, value in step_values(events(root, generation, rank)).items()
                              if step <= stop})
        if baseline or candidate:
            assert sorted(baseline) == sorted(candidate) == list(range(1, end + 1)), (baseline, candidate)
            losses[rank] = [step for step in baseline if baseline[step] != candidate[step]]
    passed = bool(losses) and not any(losses.values()) and exact(comparison)
    return {"status": "PASS" if passed else "FAIL", "steps_with_different_metrics": losses, "state": comparison}


if __name__ == "__main__":
    root, world, end, *reference = sys.argv[1:]
    root, world, end = Path(root), int(world), int(end)
    outcome = compare(Path(reference[0]), root, world, end) if reference else verify(root, world, end)
    name = "comparison.json" if reference else "result.json"
    (root / name).write_text(json.dumps(outcome, indent=2) + "\n")
    print(outcome["status"], name, flush=True)
    if outcome["status"] != "PASS":
        raise SystemExit(1)
