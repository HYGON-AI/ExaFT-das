# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Verify profiler events against an actual Bridge recovery run."""

import argparse
import json
from pathlib import Path

from profiler import read_events, summarize


def verify(case_dir, world, end):
    events = read_events(case_dir / "profile")
    before = [row for row in events if row["generation"] == 0]
    after = [row for row in events if row["generation"] == 1]
    resume = json.loads((case_dir / "control/restart.1.json").read_text())["step"]
    assert {row["rank"] for row in before if row["event"] == "commit" and row["step"] == resume} == set(range(world))
    assert {row["rank"] for row in after if row["event"] == "load" and row["step"] == resume} == set(range(world))
    ready = [row for row in after if row["event"] == "trigger"]
    for trigger in ready:
        rows = [row for row in after if row.get("request") == trigger["request"] and row["rank"] == trigger["rank"]]
        stages = {row["event"]: row for row in rows}
        assert {"stage", "foreground", "submit", "commit"} <= stages.keys(), rows
        assert stages["commit"]["step"] == trigger["step"]
        assert stages["submit"]["start"] <= stages["submit"]["end"] <= stages["commit"]["at"]
        if stages["submit"]["writer"]:
            assert stages["write_end"]["ok"] and stages["write_end"]["end"] <= stages["commit"]["at"]
    assert len(ready) == (end - resume) // 2 * world, ready

    stats = summarize(events)
    job = stats["job"]
    assert job["k_current"]["value"] == job["k_durable"]["value"] == end, job
    assert job["A"]["value"] == 0, job
    for name in ("tau", "D", "Q", "W", "B", "S", "M", "C", "inflight"):
        assert job[name]["valid"], (name, job)
    assert all(job[name]["value"] > 0 for name in ("S", "M", "C", "inflight")), job

    final = case_dir / "checkpoints" / f"iter_{end:07d}"
    stored = sum(path.stat().st_size for path in final.rglob("*") if path.is_file() and not path.is_symlink())
    assert job["S"]["value"] == stored, (job["S"], stored)
    result = {"status": "PASS", "resume": resume, "world": world, "counts": {
        kind: sum(row["event"] == kind for row in events) for kind in sorted({row["event"] for row in events})
    }, "summary": stats}
    (case_dir / "profiler.result.json").write_text(json.dumps(result, indent=2) + "\n")
    print("PASS profiler, native asynchronous commits and recovery")


def verify_reuse(case_dir, world, end):
    events = read_events(case_dir / "profile")
    triggers = {(row["rank"], row["request"]): row["step"] for row in events if row["event"] == "trigger"}
    samples = {(row["rank"], triggers[row["rank"], row["request"]]): row
               for row in events if row["event"] == "memory"}
    accounting = {}
    for rank in range(world):
        first, reused = samples[rank, end - 2], samples[rank, end]
        assert reused["observed"] and first["shm"] == reused["shm"] and reused["shm"], (rank, end)
        assert all(reused["inflight"].get(key) == size for key, size in reused["shm"].items()), (rank, end)
        accounting[rank] = {"shared_bytes": sum(reused["shm"].values()),
                            "inflight_bytes": sum(reused["inflight"].values())}
    summary = summarize(events)
    assert summary["job"]["k_durable"]["value"] == end
    assert summary["job"]["inflight"]["value"] >= summary["job"]["M"]["value"]
    (case_dir / "profiler.result.json").write_text(json.dumps(
        {"status": "PASS", "step": end, "ranks": accounting, "summary": summary}, indent=2) + "\n")
    print("PASS profiler reused SHM accounting and native completion")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case_dir", type=Path)
    parser.add_argument("world", type=int)
    parser.add_argument("end", type=int)
    parser.add_argument("--reuse-only", action="store_true")
    args = parser.parse_args()
    check = verify_reuse if args.reuse_only else verify
    check(args.case_dir, args.world, args.end)
