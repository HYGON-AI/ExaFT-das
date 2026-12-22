# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Compare all saved tensor blocks and all per-step unrounded loss values."""

import json
from pathlib import Path
import sys


def read_events(root, generation, rank):
    return [json.loads(line) for line in (root / f"events.g{generation}.r{rank}.jsonl").read_text().splitlines()]


def step_values(events):
    return {event["step"]: {name: event[name] for name in ("loss", "samples", "lr", "skipped")}
            for event in events if event["event"] == "step"}


def compare_fingerprints(reference, case, step):
    name = f"fingerprint.{step}.json"
    baseline = json.loads((reference / name).read_text())
    candidate = json.loads((case / name).read_text())
    comparison = {}
    for field in ("model", "optimizer", "rng"):
        keys = baseline[field].keys() | candidate[field].keys()
        changed = sorted(key for key in keys if baseline[field].get(key) != candidate[field].get(key))
        comparison[field] = {"compared": len(keys), "changed": changed}
    for field in ("scheduler", "step", "samples"):
        comparison[field] = {"equal": baseline[field] == candidate[field],
                             "baseline": baseline[field], "candidate": candidate[field]}
    return comparison


def exact(comparison):
    return (all(not comparison[key]["changed"] for key in ("model", "optimizer", "rng"))
            and all(comparison[key]["equal"] for key in ("scheduler", "step", "samples")))


def main(root, world, end):
    continuous, before, after = (root / name for name in ("continuous", "before_restart", "after_restart"))
    losses = {}
    load_steps = {}
    expected_samples = json.loads((continuous / "fingerprint.4.json").read_text())["samples"]
    for rank in range(world):
        reference = step_values(read_events(continuous, 0, rank))
        resume_events = read_events(after, 0, rank)
        candidate = step_values(read_events(before, 0, rank)) | step_values(resume_events)
        loads = [e for e in resume_events if e["event"] == "loaded"]
        assert len(loads) == 1 and loads[0]["step"] == 4 and loads[0]["samples"] == expected_samples, loads
        load_steps[rank] = loads[0]["step"]
        if not reference and not candidate:
            continue
        assert sorted(reference) == sorted(candidate) == list(range(1, end + 1)), (reference, candidate)
        losses[rank] = {
            step: {"baseline": reference[step], "resumed": candidate[step], "equal": reference[step] == candidate[step]}
            for step in reference
        }
    assert losses, "No rank provided exact loss values"
    states = {step: compare_fingerprints(continuous, case, step)
              for case, step in ((before, 2), (before, 4), (after, end))}
    passed = all(exact(state) for state in states.values()) and all(
        value["equal"] for rank in losses.values() for value in rank.values())
    result = {"status": "PASS" if passed else "FAIL", "resume_steps": load_steps, "steps": losses, "states": states}
    (root / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["status"], "resume precision", flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
