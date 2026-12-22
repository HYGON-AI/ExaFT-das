# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Check per-rank exact replay, process reuse and recovery timings for the same workload."""

import json
from itertools import combinations
from math import isfinite
from pathlib import Path
import sys


def events(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def select(items, event):
    return [item for item in items if item["event"] == event]


def one(items, event):
    (item,) = select(items, event)
    return item


def state(data):
    return {key: data[key] for key in ("model", "optimizer", "scheduler", "rng", "samples", "step")}


def compare(actual, expected, label):
    assert actual.keys() == expected.keys(), (label, actual.keys() ^ expected.keys())
    for key, value in expected.items():
        assert actual[key] == value, (label, key, actual[key], value)


def differences(left, right):
    for field in ("loss", "checkpoints"):
        assert left[field].keys() == right[field].keys(), field
    deltas = {}
    changes = {}
    for key, value in left["loss"].items():
        other = right["loss"][key]
        assert (value is None) == (other is None), key
        if value != other:
            deltas[key] = abs(value - other)
    for key, saved in left["checkpoints"].items():
        changed = [field for field in saved if saved[field] != right["checkpoints"][key][field]]
        if changed:
            changes[key] = changed
    return dict(status="FAIL" if deltas or changes else "PASS", loss_deltas=deltas,
                max_abs_loss_delta=max(deltas.values(), default=0), state_differences=changes)


def analyze(root, mode):
    supervisor = events(root / "supervisor.jsonl")
    one(supervisor, "COMPLETED")
    released = one(supervisor, "TRAIN_RELEASED")["ns"]
    request = json.loads((root / "g0-r0/request.json").read_text())
    world = request["world"]
    end, interval, batch, victim = {2: (6, 2, 8, 1), 16: (20, 4, 64, 11)}[world]
    source = 2 if world == 2 else 8
    ranks = list(range(world))
    warm = mode == "warm"
    recovery = mode != "baseline"
    initial = [e for e in select(supervisor, "PROVISIONING") if e["slot"]["generation"] == 0]
    assert [e["slot"]["rank"] for e in initial] == ranks
    spares = [e for e in select(supervisor, "PROVISIONING") if e["standby"]]
    assert [e["slot"]["rank"] for e in spares] == (ranks[world // 2:] if warm else [])
    for standby in spares:
        rank = standby["slot"]["rank"]
        history = events(root / f"g1-r{rank}/events.jsonl")
        ready = one(history, "READY")
        assert ready["worker"]["slot"] == standby["slot"]
        prepared = one(history, "PREWARMED")
        assert prepared["cpu_shm"] and prepared["jit"] and prepared["pid"] == ready["worker"]["pid"]
        assert prepared["ns"] < ready["ns"] < released
        assert max(e["ns"] for e in initial) < ready["ns"]
        if rank != victim:
            assert not select(history, "ACTIVE")
            assert any(e["slot"] == standby["slot"] for e in select(supervisor, "CANCELLED"))
    assert len(select(supervisor, "READY")) == len(spares)
    if recovery:
        fault = one(supervisor, "FAULT")
        assert fault["rank"] == victim and fault["status"] == -9 and fault["generation"] == 0
        assert fault["source"] == "worker-exit" and fault["job"] == request["slot"]["job"]
        assert (fault["host"], fault["device"]) == (initial[victim]["slot"]["host"], victim % (world // 2))
        plan = one(supervisor, "RECOVERY")["plan"]
        survivors = [rank for rank in ranks if rank != victim]
        assert plan["source_iteration"] == source and plan["generation"] == 1
        assert plan.get("activate_ranks", []) == ([victim] if warm else [])
        assert plan["launch_ranks"] == ([] if warm else [victim])
        assert not plan["restart_ranks"] and plan["rejoin_ranks"] == survivors
        for name in ("REJOIN", "REJOINED"):
            assert [s["worker"]["slot"]["rank"] for s in select(supervisor, name)] == survivors
        assert not any(s["slot"]["generation"] == 0 for s in select(supervisor, "CANCELLED"))
        assert len(select(supervisor, "PROVISIONING")) == world + (len(spares) if warm else 1)
        restore = json.loads((root / "restore.json").read_text())
        assert (restore["step"], restore["samples"], restore["world"]) == (source, source * batch, world)
    else:
        assert not select(supervisor, "FAULT") and not select(supervisor, "RECOVERY")
        assert len(select(supervisor, "PROVISIONING")) == world
    checkpoints, losses, timings, retained = {}, {}, [], {}
    replay_differences = {}
    for rank in ranks:
        for generation in range(1 + int(recovery)):
            kept = generation and rank != victim
            name = f"rejoin1-r{rank}" if kept else f"g{generation}-r{rank}"
            directory = root / name
            activity = events(directory / "events.jsonl")
            audit = events(directory / "audit.jsonl")
            runtime = one(activity, "RUNTIME")
            assert runtime["middleware"].endswith("/libftccl_midware.so")
            assert all(entry["pid"] == runtime["pid"] for entry in audit)
            if kept:
                original = one(before, "RUNTIME")
                identity = {key: runtime[key] for key in ("pid", "start_ticks", "slurm_step")}
                assert all(original[k] == v for k, v in identity.items()) and runtime["slurm_step"]
                assert one(activity, "REJOINED")["worker"] == one(before, "ACTIVE")["worker"]
                assert one(before, "REJOIN_RECEIVED")["ns"] < one(before, "GROUP_CLOSED")["ns"] < runtime["ns"]
                retained[rank] = identity
            else:
                assert one(activity, "ACTIVE")["worker"] == one(activity, "READY")["worker"]
            if not generation:
                before = activity
                checkpoints[f"{rank}/0"] = state(one(audit, "initial"))
                assert released <= one(activity, "TRAIN_ENTER")["ns"]
            start = source if generation else 0
            stop = source + 1 if recovery and not generation else end
            expected = list(range(start + interval, stop + 1, interval))
            saves = select(audit, "save")
            submitted, committed = select(activity, "SUBMITTED"), select(activity, "COMMITTED")
            assert [s["step"] for s in saves] == [s["step"] for s in submitted] == expected, name
            assert [c["step"] for c in committed] == expected, name
            assert all(s["worker_cpu_shm"] and s["queue_cpu_shm"] and s["ns"] < c["ns"]
                       for s, c in zip(submitted, committed))
            if generation and warm and rank == victim:
                assert {s["writer_pid"] for s in submitted} == {one(activity, "PREWARMED")["writer_pid"]}
            for save in saves:
                assert save["samples"] == save["step"] * batch
                checkpoints[f"{rank}/{save['step']}"] = state(save)
            steps = select(audit, "update")
            assert [item["step"] for item in steps] == list(range(start + 1, stop + 1)), name
            for item in steps:
                assert item["samples"] == item["step"] * batch and item["skipped"] == 0
                key = f"{rank}/{item['step']}"
                assert item["loss"] is None or isfinite(item["loss"])
                if key in losses and losses[key] != item["loss"]:
                    replay_differences[key] = [losses[key], item["loss"]]
                losses[key] = item["loss"]
            if stop == end:
                one(activity, "FINISHED")
            if generation:
                compare(state(one(audit, "load")), checkpoints[f"{rank}/{source}"], name + " restore")
                restored = one(activity, "RESTORED")
                assert restored["step"] == source and restored["samples"] == source * batch
                timings.append(dict(restore=restored["ns"], first_update=steps[0]["ns"],
                                    new_progress=steps[1]["ns"], next_commit=committed[0]["ns"]))
            elif rank == victim and recovery:
                kill = one(audit, "inject")
                assert kill["signal"] == "SIGKILL" and kill["pid"] == fault["pid"] == runtime["pid"]
                assert kill["step"] == source + 1 and kill["ns"] > committed[-1]["ns"]
            else:
                assert not select(audit, "inject")
    for step in range(1, end + 1):
        assert any(losses[f"{r}/{step}"] is not None for r in ranks)
    result = dict(status="FAIL" if replay_differences else "PASS", replay_differences=replay_differences,
                  loss=losses, checkpoints=checkpoints, retained=retained,
                  release_ns=released, start_ns=initial[0]["ns"])
    if not recovery:
        return result
    spare = root / f"g1-r{victim}"
    history = events(spare / "events.jsonl")
    ready = one(history, "READY")
    active = one(history, "ACTIVE")
    if warm:
        assert one(supervisor, "ACTIVE")["worker"] == ready["worker"]
        assert ready["worker"] in [s["worker"] for s in select(supervisor, "READY")]
    resource_ns = int((spare / "resource.ns").read_text())
    provision = next(e for e in supervisor if e["event"] == "PROVISIONING"
                     and e["slot"] == ready["worker"]["slot"])
    detection = fault["ns"]
    assert (ready["ns"] < detection) == warm and active["ns"] > detection
    assert (provision["ns"] < detection) == warm
    times = dict(resource=resource_ns, environment=one(history, "ENV_READY")["ns"], active=active["ns"])
    times.update({key: max(t[key] for t in timings) for key in timings[0]})
    metrics = {name: max(0, (stamp - detection) / 1e9) for name, stamp in times.items()}
    metrics.update(prepare_seconds=(ready["ns"] - provision["ns"]) / 1e9,
                   reserve_device_hours=(active["ns"] - resource_ns) * (world // 2) / 3.6e12,
                   prefault_device_hours=max(0, (detection - resource_ns) * (world // 2) / 3.6e12),
                   injection_to_detection=(detection - kill["ns"]) / 1e9)
    result.update(metrics=metrics, fault=fault, standby=ready["worker"])
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("comparison requires assertions enabled")
    paths = list(map(Path, sys.argv[1:]))
    if not 1 <= len(paths) <= 3:
        raise SystemExit("compare.py BASELINE [COLD [WARM]] or compare.py COLD WARM")
    modes = ("baseline", "cold", "warm")
    if len(paths) == 2 and (paths[0] / "fault.0.json").exists():
        modes = ("cold", "warm")
    results = {mode: analyze(path, mode) for mode, path in zip(modes, paths)}
    pairs = {f"{a}_vs_{b}": differences(results[a], results[b]) for a, b in combinations(results, 2)}
    passed = all(item["status"] == "PASS" for item in [*results.values(), *pairs.values()])
    print(json.dumps(dict(status="PASS" if passed else "FAIL", pairs=pairs, **results), indent=2, allow_nan=False))
    raise SystemExit(0 if passed else 1)
