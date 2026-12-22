# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Validate the Cost Model against the archived stage-three HCU traces."""

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shlex
import sys

MIDDLEWARE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MIDDLEWARE / "python"))

from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint.cost_model import (
    inputs_from_profile, predict, solve, solve_profile,
)
from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint.profiler import (
    _duration, _group_requests, _overlap, _request_values, _union_storages, read_events,
)
from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint.risk_model import (
    explicit_task_rate, historical_task_rate,
)


def request_steps(rows):
    return {group[0]["trigger"]["step"]: group for group in _group_requests(rows).values()
            if 0 in group and "trigger" in group[0]}


def comparison(calibration, recovery, interval):
    groups = request_steps(recovery)
    prior, target = sorted(groups)[-2:]
    assert target - prior == interval
    earlier, actual = groups[prior], groups[target]
    critical = max(actual.values(), key=lambda row: _request_values(row)["T_foreground"])
    foreground = critical["foreground"]
    timings = _request_values(critical)
    origin = max(row["foreground"]["end"] for row in earlier.values())
    end = max(row["foreground"]["end"] for row in actual.values())
    cutoff = max(row["memory"]["wall_ns"] for row in earlier.values())
    prefix = [row for row in recovery if row["wall_ns"] <= cutoff]
    inputs = inputs_from_profile(prefix, calibration_events=calibration, legacy_trace=True)
    risk = explicit_task_rate(0, scope="task_rollback")
    candidate = predict(inputs, risk, interval, horizon_steps=interval)
    assert candidate.feasible and candidate.durable_step == prior
    modeled = candidate.saves[-1]
    writes = [(row["write_end"]["start"], row["write_end"]["end"])
              for row in earlier.values() if row["submit"]["writer"]]
    count_overlap = {}
    step_ends = {}
    for entry in recovery:
        if entry["event"] != "step" or not prior < entry["step"] <= target:
            continue
        step = entry["step"]
        actual_overlap = any(lo < entry["end"] and entry["start"] < hi for lo, hi in writes)
        count_overlap[step] = count_overlap.get(step, False) or actual_overlap
        step_ends[step] = max(step_ends.get(step, 0), entry["end"])
    assert len(count_overlap) == interval and len(step_ends) == interval
    commit = earlier[0]["commit"]["at"]
    assert max(hi for _, hi in writes) < commit <= end
    changes = [(when, step, None) for step, when in step_ends.items()] + [(commit, None, prior)]
    age_area = 0.0
    left, step, durable = origin, prior, inputs.durable_step
    for when, trained, saved in sorted(changes, key=lambda change: change[0]):
        age_area += _duration(left, when) * (step - durable)
        step = step if trained is None else trained
        durable = durable if saved is None else saved
        left = when
    age_area += _duration(left, end) * (step - durable)
    reuse_wait = _overlap(foreground["start"], foreground["end"],
                          [(entry["start"], entry["end"]) for entry in critical.get("blocked", ())])
    node, = inputs.memory
    previous_cache = _union_storages(row["memory"]["shm"] for row in earlier.values())
    after_cache = _union_storages(row["memory"]["shm"] for row in actual.values())
    extra_cache = sum(size for key, size in after_cache.items() if key not in previous_cache)
    observed_transient = _union_storages(row["memory"]["inflight"] for row in actual.values())
    transient_bytes = sum(size for key, size in observed_transient.items() if key not in after_cache)
    paired = {
        "foreground_seconds": (timings["T_foreground"], modeled.end - modeled.start),
        "foreground_B_seconds": (timings["B"], modeled.reuse_wait + modeled.queue_wait),
        "reuse_wait_seconds": (reuse_wait, modeled.reuse_wait),
        "writer_overlap_fraction": (sum(count_overlap.values()) / interval, candidate.p_background),
        "time_weighted_unprotected_steps": (age_area / _duration(origin, end), candidate.A_bar),
        "prior_global_commit_seconds": (_duration(origin, commit), dict(candidate.commits)[prior]),
        "new_buffer_bytes_at_sample": (extra_cache + transient_bytes, candidate.memory[node]),
    }
    return {
        "interval_steps": interval,
        "validation_run": recovery[0]["run"],
        "generation": recovery[0]["generation"],
        "anchor_step": prior,
        "anchor_durable_step": inputs.durable_step,
        "target_step": target,
        "durable_at_end": candidate.durable_step,
        "notes": "Memory compares the new reserved SHM and observable request-only bytes at the sample. This is not a sampled high-water trace.",
        "comparisons": {name: {"observed": measured, "predicted": predicted, "error": predicted - measured}
                        for name, (measured, predicted) in paired.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True, help="Extracted stage-three evidence archive.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--f-min", type=int, required=True)
    parser.add_argument("--f-max", type=int, required=True)
    parser.add_argument("--horizon-steps", type=int, required=True)
    args = parser.parse_args()
    evidence = args.evidence
    calibration = read_events(evidence / "shm-reuse/profile")
    recovery = read_events(evidence / "recovery/profile")
    generation = max(row["generation"] for row in recovery)
    latest_recovery = [row for row in recovery if row["generation"] == generation]
    intervals = []
    for name in ("shm-reuse", "recovery"):
        command = shlex.split((evidence / name / "command.sh").read_text())
        intervals.extend(int(arg.split("=")[1]) for arg in command if arg.startswith("checkpoint.save_interval="))
    assert len(intervals) == 2 and len(set(intervals)) == 1, intervals

    error, checked = 0.0, 0
    for rows in (calibration, recovery):
        for group in _group_requests(rows).values():
            for row in group.values():
                values = _request_values(row)
                if "D" in values:
                    error = max(error, abs(values["D"] + values["B"] - values["T_foreground"]))
                    checked += 1
    assert checked and error < 1e-10

    inputs = inputs_from_profile(calibration, legacy_trace=True)
    t3 = comparison(calibration, latest_recovery, intervals[0])
    strict = solve_profile(calibration, explicit_task_rate(0, scope="task_rollback"),
                           args.f_min, args.f_max, horizon_steps=args.horizon_steps)
    assert strict.status == "insufficient_data"
    history = json.loads((MIDDLEWARE / "experiments/dynamic_checkpoint/historical_faults.json").read_text())

    args.output.mkdir(parents=True, exist_ok=True)
    best = []
    fields = ("f", "tau", "D_per_step", "B", "I", "A_bar", "R", "C_run", "J",
              "p_background", "memory", "pending_peak", "feasible", "reason")
    with (args.output / "candidate_costs.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=("accelerators", "historical_events_per_hour", *fields))
        writer.writeheader()
        for task in history["tasks"]:
            rate = historical_task_rate(task["fault_count"], task["days"] * 24, source=history["source"])
            solution = solve(inputs, rate, args.f_min, args.f_max, horizon_steps=args.horizon_steps,
                             historical_scenario=True)
            assert solution.status == "ok", solution.reason
            best_candidate = next(row for row in solution.candidates if row.f == solution.f_optimal)
            best.append({"accelerators": task["accelerators"], "risk": asdict(rate),
                         "lambda_per_second": solution.lambda_per_second,
                         **{key: getattr(best_candidate, key) for key in fields}})
            for row in solution.candidates:
                writer.writerow({
                    "accelerators": task["accelerators"], "historical_events_per_hour": rate.rate,
                    **{key: getattr(row, key) for key in fields if key not in ("memory", "reason")},
                    "memory": json.dumps(row.memory), "reason": " | ".join(row.reason),
                })

    stages = {}
    for name in ("recovery", "shm-reuse"):
        path = evidence / name / "result.json"
        assert json.loads(path.read_text())["status"] == "PASS"
        stages[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    summary = {"T1": {"paired_rank_requests": checked, "max_accounting_error_seconds": error},
               "T3": t3, "T4": best, "T7_archived_result_sha256": stages,
               "strict_archived_profile": {"status": strict.status, "reason": strict.reason},
               "sweep": {"f_min": args.f_min, "f_max": args.f_max, "horizon_steps": args.horizon_steps,
                         "units": "seconds per Step unless otherwise stated",
                         "comparison_scope": "Only the observed fixed interval has a held-out trace."},
               "fitting_inputs": asdict(inputs)}
    (args.output / "offline_report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                                    encoding="utf-8")
    print(f"Compared {checked} rank-requests and the held-out f={intervals[0]} trace.")
    for task in best:
        print(f'{task["accelerators"]} devices: scenario f*={task["f"]}, J={task["J"]:.8f} s/Step')


if __name__ == "__main__":
    main()
