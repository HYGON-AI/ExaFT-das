# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Verify fault timing, FTCCL restart actions, full state and exact loss."""

import json
from pathlib import Path
import sys

from compare_precision import compare_fingerprints, exact, read_events, step_values
from verify_case import checkpoint_fingerprint, checkpoint_inventory


def read(path):
    return json.loads(path.read_text())


def verify(root, reference, world, end):
    control = root / "control"
    injection = read(root / "injection.json")
    resume = read(control / "restart.1.json")
    faults = [read(control / name) for name in resume["faults"]]
    victim = str(injection["rank"])
    victim_host = read_events(root, 0, injection["rank"])[0]["host"]
    assert any(fault["host"] == victim_host and fault["exit_statuses"].get(victim) == -9
               and fault["pids"][victim] == injection["pid"]
               for fault in faults), (injection, faults)
    assert resume["step"] == injection["prior_durable_step"] and resume["world_size"] == world, resume
    stopped = [read(path) for path in sorted(control.glob("stopped.0.*.json"))]
    restarted = [read(path) for path in sorted(control.glob("restarting.1.*.json"))]
    assert stopped and len(restarted) == len(stopped), stopped
    assert all(not receipt["remaining_pids"] for receipt in stopped), stopped
    if "writer_pid" in injection:
        assert any(receipt["host"] == victim_host and injection["writer_pid"] in receipt["orphan_pids"]
                   for receipt in stopped), stopped
    assert all(receipt["source"] == resume for receipt in restarted), restarted
    assert read(control / "latest-committed.json")["step"] == end
    assert int((root / "checkpoints/latest_checkpointed_iteration.txt").read_text()) == end

    losses = {}
    hosts = set()
    writers = set()
    loads = {}
    resume_step = resume["step"]
    for rank in range(world):
        before = read_events(root, 0, rank)
        after = read_events(root, 1, rank)
        assert before[0]["world"] == after[0]["world"] == world
        assert before[0]["host"] == after[0]["host"]
        hosts.add(after[0]["host"])
        assert before[0]["pid"] != after[0]["pid"] and after[-1]["event"] == "finished"
        assert any("libftccl_midware.so" in path for path in after[0]["libraries"]), after[0]
        loaded = [event for event in after if event["event"] == "loaded"]
        assert len(loaded) == 1 and loaded[0]["step"] == resume_step, loaded
        saved = [event for event in after if event["event"] == "submitted"]
        assert [event["step"] for event in saved] == list(range(resume_step + 2, end + 1, 2)), saved
        assert all(event["queue_cpu_shm"] and event["worker_cpu_shm"] for event in saved), saved
        assert [event["step"] for event in after if event["event"] == "committed"] == [e["step"] for e in saved]
        writers.update((event["host"], event["writer_pid"])
                       for event in before if event["event"] == "submitted" and event["writer_pid"] is not None)
        loads[rank] = loaded[0]
        baseline = step_values(read_events(reference, 0, rank))
        kept = {step: value for step, value in step_values(before).items() if step <= resume_step}
        candidate = kept | step_values(after)
        if baseline or candidate:
            assert sorted(baseline) == sorted(candidate) == list(range(1, end + 1))
            losses[rank] = {
                step: {"baseline": baseline[step], "recovered": candidate[step], "equal": baseline[step] == candidate[step]}
                for step in baseline
            }
            assert loaded[0]["samples"] == baseline[resume_step]["samples"], loaded
    assert losses
    assert {receipt["host"] for receipt in stopped} == hosts
    assert {receipt["host"] for receipt in restarted} == hosts
    path = root / "checkpoints" / f"iter_{end:07d}"
    inventory = checkpoint_inventory(path)
    (root / f"fingerprint.{end}.json").write_text(json.dumps(checkpoint_fingerprint(path), indent=2) + "\n")
    diff = compare_fingerprints(reference, root, end)
    passed = exact(diff) and all(value["equal"] for rank in losses.values() for value in rank.values())
    result = {
        "status": "PASS" if passed else "FAIL", "fault": injection, "fault_events": faults, "restart": resume,
        "stopped": stopped, "restarting": restarted, "loads": loads, "prior_writers": sorted(writers),
        "final_checkpoint": inventory, "comparison": diff, "steps": losses,
    }
    (root / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["status"], "automatic checkpoint recovery", flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
