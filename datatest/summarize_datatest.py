#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Summarize FTCCl HSDP end-to-end datatest outputs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
from typing import Any


KEY_PATTERNS = {
    "launch": re.compile(r"FTCCL_HSDP_E2E .*"),
    "multinode": re.compile(r"FTCCL_MEGATRON_HSDP_MULTINODE .*"),
    "pending_request": re.compile(r"FTCCL_HSDP_REPLICA_REQUEST_PENDING .*"),
    "ready_plan": re.compile(r"\[forward-recovery\] ready .*"),
    "armed": re.compile(r"generation=(?P<generation>\d+) armed .*sampled_delay=(?P<delay>[0-9.]+)s"),
    "kill": re.compile(r"generation=(?P<generation>\d+) kill_monotonic=(?P<time>[0-9.]+)"),
    "physical_ranks": re.compile(r"physical(?:_failed)?_ranks=\[(?P<ranks>[^\]]*)\]"),
    "global_bypass_begin": re.compile(r"HSDP generation=(?P<generation>\d+) global FCCL bypass begin"),
    "global_bypass_done": re.compile(r"HSDP generation=(?P<generation>\d+) global FCCL bypass done"),
    "pg_rebuild": re.compile(r"HSDP generation=(?P<generation>\d+) init training process group done"),
    "state_restore": re.compile(r"HSDP generation=(?P<generation>\d+) restore training state done"),
    "recovery_ready": re.compile(r"recovery_ready\.(?P<generation>\d+)"),
    "training_complete": re.compile(r"Megatron training completed iteration=(?P<iteration>\d+)"),
}

MARKER_PREFIXES = (
    "middleware_ready",
    "recovery_armed.",
    "trigger",
    "killed.",
    "recovery_ready.",
    "training_complete.",
    "rank_exit.",
)


def read_text(path: Path) -> str:
    try:
        return path.read_text(errors="replace")
    except FileNotFoundError:
        return ""


def latest_child(root: Path, glob_pattern: str) -> str | None:
    matches = sorted(root.glob(glob_pattern), key=lambda p: p.stat().st_mtime if p.exists() else 0)
    return str(matches[-1]) if matches else None


def marker_name(path: Path) -> str:
    return path.name


def marker_matches(name: str) -> bool:
    return any(name == prefix or name.startswith(prefix) for prefix in MARKER_PREFIXES)


def collect_marker_times(sync_root: Path | None, start_time: float) -> dict[str, Any]:
    if not sync_root or not sync_root.exists():
        return {"files": {}, "relative_seconds": {}}

    files: dict[str, float] = {}
    relative: dict[str, float] = {}
    for path in sorted(sync_root.iterdir()):
        if not path.is_file():
            continue
        name = marker_name(path)
        if not marker_matches(name):
            continue
        mtime = path.stat().st_mtime
        files[name] = mtime
        relative[name] = round(mtime - start_time, 6)
    return {"files": files, "relative_seconds": relative}


def collect_lines(stage_text: str, log_root: Path | None) -> list[str]:
    lines = stage_text.splitlines()
    if log_root and log_root.exists():
        for rank_log in sorted(log_root.glob("rank*.log")):
            lines.extend(read_text(rank_log).splitlines())
    return lines


def collect_markers(lines: list[str]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "launch_line": None,
        "multinode_line": None,
        "pending_request_line": None,
        "ready_plan_lines": [],
        "armed_generations": [],
        "sampled_delays_sec": [],
        "kill_lines": [],
        "physical_rank_lines": [],
        "global_bypass_begin_generations": [],
        "global_bypass_done_generations": [],
        "pg_rebuild_generations": [],
        "state_restore_generations": [],
        "max_completed_iteration": None,
    }

    for line in lines:
        if result["launch_line"] is None and KEY_PATTERNS["launch"].search(line):
            result["launch_line"] = line
        if result["multinode_line"] is None and KEY_PATTERNS["multinode"].search(line):
            result["multinode_line"] = line
        if result["pending_request_line"] is None and KEY_PATTERNS["pending_request"].search(line):
            result["pending_request_line"] = line
        if KEY_PATTERNS["ready_plan"].search(line):
            result["ready_plan_lines"].append(line)
        armed = KEY_PATTERNS["armed"].search(line)
        if armed:
            result["armed_generations"].append(int(armed.group("generation")))
            result["sampled_delays_sec"].append(float(armed.group("delay")))
        if KEY_PATTERNS["kill"].search(line):
            result["kill_lines"].append(line)
        if KEY_PATTERNS["physical_ranks"].search(line):
            result["physical_rank_lines"].append(line)
        bypass_begin = KEY_PATTERNS["global_bypass_begin"].search(line)
        if bypass_begin:
            result["global_bypass_begin_generations"].append(int(bypass_begin.group("generation")))
        bypass_done = KEY_PATTERNS["global_bypass_done"].search(line)
        if bypass_done:
            result["global_bypass_done_generations"].append(int(bypass_done.group("generation")))
        pg_rebuild = KEY_PATTERNS["pg_rebuild"].search(line)
        if pg_rebuild:
            result["pg_rebuild_generations"].append(int(pg_rebuild.group("generation")))
        state_restore = KEY_PATTERNS["state_restore"].search(line)
        if state_restore:
            result["state_restore_generations"].append(int(state_restore.group("generation")))
        completed = KEY_PATTERNS["training_complete"].search(line)
        if completed:
            iteration = int(completed.group("iteration"))
            current = result["max_completed_iteration"]
            result["max_completed_iteration"] = iteration if current is None else max(current, iteration)

    return result


def first_relative(marker_times: dict[str, Any], name: str) -> float | None:
    return marker_times.get("relative_seconds", {}).get(name)


def min_relative_with_prefix(marker_times: dict[str, Any], prefix: str) -> float | None:
    values = [
        value
        for name, value in marker_times.get("relative_seconds", {}).items()
        if name.startswith(prefix)
    ]
    return min(values) if values else None


def max_relative_with_prefix(marker_times: dict[str, Any], prefix: str) -> float | None:
    values = [
        value
        for name, value in marker_times.get("relative_seconds", {}).items()
        if name.startswith(prefix)
    ]
    return max(values) if values else None


def derived_timings(marker_times: dict[str, Any]) -> dict[str, float | None]:
    middleware_ready = first_relative(marker_times, "middleware_ready")
    trigger = first_relative(marker_times, "trigger")
    first_recovery_ready = min_relative_with_prefix(marker_times, "recovery_ready.")
    last_training_complete = max_relative_with_prefix(marker_times, "training_complete.")
    first_armed = min_relative_with_prefix(marker_times, "recovery_armed.")

    return {
        "communicator_ready_seconds": middleware_ready,
        "first_armed_seconds": first_armed,
        "trigger_seconds": trigger,
        "first_recovery_ready_seconds": first_recovery_ready,
        "last_training_complete_seconds": last_training_complete,
        "bypass_recovery_seconds": (
            round(first_recovery_ready - trigger, 6)
            if trigger is not None and first_recovery_ready is not None
            else None
        ),
    }


def write_tsv(path: Path, metrics: dict[str, Any]) -> None:
    flat = {
        "test_name": metrics.get("test_name"),
        "exit_code": metrics.get("exit_code"),
        "wall_seconds": metrics.get("wall_seconds"),
        "communicator_ready_seconds": metrics["timings"].get("communicator_ready_seconds"),
        "bypass_recovery_seconds": metrics["timings"].get("bypass_recovery_seconds"),
        "first_armed_seconds": metrics["timings"].get("first_armed_seconds"),
        "trigger_seconds": metrics["timings"].get("trigger_seconds"),
        "first_recovery_ready_seconds": metrics["timings"].get("first_recovery_ready_seconds"),
        "last_training_complete_seconds": metrics["timings"].get("last_training_complete_seconds"),
        "slurm_job_id": metrics.get("slurm_job_id"),
        "slurm_nodelist": metrics.get("slurm_nodelist"),
        "stage_log": metrics.get("stage_log"),
        "sync_dir": metrics.get("sync_dir"),
        "log_dir": metrics.get("log_dir"),
        "armed_generations": ",".join(str(x) for x in metrics["markers"].get("armed_generations", [])),
        "sampled_delays_sec": ",".join(str(x) for x in metrics["markers"].get("sampled_delays_sec", [])),
        "global_bypass_done_generations": ",".join(str(x) for x in metrics["markers"].get("global_bypass_done_generations", [])),
        "pg_rebuild_generations": ",".join(str(x) for x in metrics["markers"].get("pg_rebuild_generations", [])),
        "state_restore_generations": ",".join(str(x) for x in metrics["markers"].get("state_restore_generations", [])),
        "max_completed_iteration": metrics["markers"].get("max_completed_iteration"),
    }
    keys = list(flat)
    path.write_text(
        "\t".join(keys) + "\n" + "\t".join("" if flat[k] is None else str(flat[k]) for k in keys) + "\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-name", required=True)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--stage-log", required=True, type=Path)
    parser.add_argument("--exit-code", required=True, type=int)
    parser.add_argument("--start-time", required=True, type=float)
    parser.add_argument("--end-time", required=True, type=float)
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--command", required=True)
    args = parser.parse_args()

    stage_text = read_text(args.stage_log)
    sync_dir_text = latest_child(args.run_dir, "sync/megatron-hsdp-multinode/*")
    log_dir_text = latest_child(args.run_dir, "logs/megatron-hsdp-multinode/*")
    sync_dir = Path(sync_dir_text) if sync_dir_text else None
    log_dir = Path(log_dir_text) if log_dir_text else None
    marker_times = collect_marker_times(sync_dir, args.start_time)
    lines = collect_lines(stage_text, log_dir)

    metrics: dict[str, Any] = {
        "test_name": args.test_name,
        "exit_code": args.exit_code,
        "wall_seconds": round(args.end_time - args.start_time, 6),
        "start_time_unix": args.start_time,
        "end_time_unix": args.end_time,
        "command": args.command,
        "repo_root": str(args.repo_root),
        "run_dir": str(args.run_dir),
        "stage_log": str(args.stage_log),
        "sync_dir": sync_dir_text,
        "log_dir": log_dir_text,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_nodelist": os.environ.get("SLURM_JOB_NODELIST"),
        "marker_times": marker_times,
        "timings": derived_timings(marker_times),
        "markers": collect_markers(lines),
    }

    args.run_dir.mkdir(parents=True, exist_ok=True)
    (args.run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    write_tsv(args.run_dir / "metrics.tsv", metrics)
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
