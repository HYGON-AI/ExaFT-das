# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""CAR supervisor and worker protocol on the existing private shared run directory.

Only the supervisor commits progress and publishes a recovery decision. File
coordination remains usable after the training communicator is interrupted.
"""
import time
from dataclasses import replace
from pathlib import Path

from . import migration
from .car_control import commit_iteration, recovery_decision, validate_decision

checkpoint_exit_code = 75


def wait_for_commit(root, iteration, timeout):
    deadline = time.monotonic() + timeout
    while True:
        if (Path(root) / "fault.json").exists():
            return False
        if (Path(root) / f"iteration.{iteration}/committed.json").exists():
            return True
        if time.monotonic() >= deadline:
            raise TimeoutError(f"CAR commit timed out at iteration {iteration}")
        time.sleep(0.02)


def apply_decision(decision, plan, original_rank, argv, environ):
    recovery = validate_decision(decision, plan)
    if original_rank not in recovery.active_ranks:
        raise ValueError("retired rank cannot enter the recovered topology")
    environ["RANK"] = str(recovery.active_ranks.index(original_rank))
    environ["WORLD_SIZE"] = str(len(recovery.active_ranks))
    for option, value in recovery.argv_overrides.items():
        result = []
        index = 0
        while index < len(argv):
            token = argv[index]
            if token == option:
                index += 2
            elif token.startswith(option + "="):
                index += 1
            else:
                result.append(token)
                index += 1
        argv[:] = result + [option, value]


def _successful_exit(root, identity, generation, source_iteration):
    rank, incarnation = identity
    try:
        worker = migration.read_json(root / f"worker.{rank}.{incarnation}.json")
        complete = migration.read_json(root / f"complete.{rank}.json")
        progress = migration.read_json(root / f"progress.{rank}.json")
        exited = migration.read_json(root / f"exit.{rank}.{incarnation}.json")
        return (worker["rank"] == rank and worker["incarnation"] == incarnation
                and complete["rank"] == progress["rank"] == rank
                and complete["pid"] == progress["pid"] == worker["pid"]
                and complete["generation"] == progress["generation"] == generation
                and complete["iteration"] >= progress["iteration"] > source_iteration
                and exited["status"] == 0)
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        return False


def _wait(root, names, handles, allowed_dead, timeout, completed=None):
    deadline = time.monotonic() + timeout
    while not all((root / name).exists() for name in names):
        for identity, handle in handles.items():
            if identity not in allowed_dead:
                status = handle.poll()
                if status is not None:
                    if (status == 0 and completed is not None and identity in completed
                            and _successful_exit(root, identity, *completed[identity])):
                        continue
                    raise RuntimeError(f"CAR worker {identity} exited before {names}")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"CAR waiting for {names}")
        time.sleep(0.02)


def _observe_recovery(root, decision, model, restored, launch_seconds):
    strategy = model.registry[decision["strategy"]]
    profile = getattr(strategy, "profile", None)
    if profile is not None:
        phases = profile.observe(root, decision, restored, launch_seconds)
        model.observe_recovery(decision["strategy"], decision["topology"], phases)


def supervise(root, plan, handles, launch, probe, model, timeout, no_fault=False):
    root = Path(root)
    deadline = time.monotonic() + timeout
    latest_path = root / "car.latest.json"
    iteration = migration.read_json(latest_path)["iteration"] + 1 if latest_path.exists() else plan.iteration
    probed = False
    previous_samples = None
    while True:
        deaths = []
        for placement in plan.before:
            identity = placement.rank, placement.incarnation
            path = root / f"exit.{placement.rank}.{placement.incarnation}.json"
            if path.exists():
                status = migration.read_json(path)["status"]
                if status != 0:
                    if placement.rank not in plan.victims:
                        raise RuntimeError(f"unexpected CAR worker exit {identity}: {status}")
                    deaths.append(placement.rank)
            elif handles[identity].poll() is not None:
                raise RuntimeError(f"CAR worker channel {identity} ended without a confirmed process exit")
        if deaths:
            if no_fault or not latest_path.exists():
                raise RuntimeError("CAR failure occurred before a complete recoverable state was committed")
            if tuple(deaths) == plan.victims:
                if not probed:
                    probe()
                    probed = True
                break
        if not deaths:
            manifest = commit_iteration(root, plan, iteration)
            if manifest:
                records = manifest["ranks"]
                samples = records[0]["consumed_train_samples"]
                if previous_samples is not None and all("training_seconds" in r for r in records):
                    model.observe_training(records[0]["topology"], samples - previous_samples,
                                           max(r["training_seconds"] for r in records))
                previous_samples = samples
                migration.write_json(root / "car.profile.json", model.to_dict())
                iteration += 1
            if latest_path.exists() and not probed:
                probe()
                probed = True
            if all((root / f"complete.{r}.json").exists() for r in range(plan.world_size)):
                if not no_fault:
                    raise RuntimeError("CAR run finished without a confirmed failure")
                result = dict(status="PASS", mode="control", world_size=plan.world_size)
                migration.write_json(root / "result.json", result)
                return result
        if time.monotonic() >= deadline:
            raise TimeoutError("CAR timed out before a confirmed failure/completion")
        time.sleep(0.02)

    migration.write_json(root / "fault.json", dict(generation=plan.generation, iteration=plan.iteration,
                         failed_ranks=list(plan.victims), source="worker-exit",
                         committed_iteration=migration.read_json(latest_path)["iteration"]))
    dead = {(r, 0) for r in plan.victims}
    _wait(root, [f"interrupted.{r}.json" for r in range(plan.world_size) if r not in plan.victims], handles, dead, timeout)
    decision = recovery_decision(root, plan, model)
    recovery = validate_decision(decision, plan, registry=model.registry)
    # Fresh run directory + one supervisor + one event: one immutable decision.
    if (root / "car.decision.json").exists():
        raise RuntimeError("CAR decision was already published for this generation")
    migration.write_json(root / "car.decision.json", decision)
    migration.write_json(root / "activate.json", dict(generation=plan.generation, iteration=plan.iteration))
    started = time.monotonic()
    removed = set(range(plan.world_size)) - set(recovery.active_ranks)
    dead |= {(r, 0) for r in removed | set(recovery.restart_ranks)}
    if recovery.restart_ranks:
        _wait(root, [f"exit.{r}.0.json" for r in recovery.restart_ranks], handles, dead, timeout)
        for rank in recovery.restart_ranks:
            status = migration.read_json(root / f"exit.{rank}.0.json")["status"]
            if rank not in plan.victims and status != checkpoint_exit_code:
                raise RuntimeError(f"CAR survivor {rank} did not acknowledge planned restart: {status}")
    for rank in recovery.launch_ranks:
        placement = plan.after[rank]
        launch(replace(placement, incarnation=plan.before[rank].incarnation + 1))
    active = list(recovery.active_ranks)
    identities = [(r, plan.before[r].incarnation + (r in recovery.launch_ranks)) for r in active]
    _wait(root, [f"worker.{r}.{inc}.json" for r, inc in identities], handles, dead, timeout)
    launch_seconds = time.monotonic() - started
    _wait(root, [f"restored.{r}.json" for r in active], handles, dead, timeout)
    restored = [migration.read_json(root / f"restored.{r}.json") for r in active]
    manifest = migration.read_json(root / f"iteration.{decision['source_iteration']}/committed.json")
    for record, (rank, incarnation) in zip(restored, identities):
        identity = migration.read_json(root / f"worker.{rank}.{incarnation}.json")
        if (record["rank"] != rank or record["pid"] != identity["pid"]
                or record["iteration"] != decision["source_iteration"] or record["generation"] != plan.generation
                or record["digest"] != manifest["ranks"][rank]["digest"]):
            raise ValueError("CAR restored state or process identity differs from the decision")
    _observe_recovery(root, decision, model, restored, launch_seconds)
    migration.write_json(root / "car.profile.json", model.to_dict())
    completed = {identity: (plan.generation, decision["source_iteration"]) for identity in identities}
    _wait(root, [f"complete.{r}.json" for r in active], handles, dead, timeout, completed)
    for rank, incarnation in identities:
        complete = migration.read_json(root / f"complete.{rank}.json")
        identity = migration.read_json(root / f"worker.{rank}.{incarnation}.json")
        progress = migration.read_json(root / f"progress.{rank}.json")
        if (complete["pid"] != identity["pid"] or complete["generation"] != plan.generation
                or progress["pid"] != identity["pid"] or progress["generation"] != plan.generation
                or complete["iteration"] < progress["iteration"] or progress["iteration"] <= decision["source_iteration"]):
            raise ValueError("CAR did not advance after restoring the selected state")
    # Skip the first recovered iteration when updating steady-state throughput.
    progress = [migration.read_json(root / f"progress.{r}.json") for r in active]
    if all(r["iteration"] > decision["source_iteration"] + 1 for r in progress):
        model.observe_training(decision["topology"], decision["topology"]["global_batch_size"],
                               max(r["training_seconds"] for r in progress))
    _wait(root, [f"exit.{r}.{inc}.json" for r, inc in identities], handles, dead, timeout, completed)
    if any(migration.read_json(root / f"exit.{r}.{inc}.json")["status"] != 0 for r, inc in identities):
        raise RuntimeError("CAR recovered worker failed after resumption")
    migration.write_json(root / "car.profile.json", model.to_dict())
    result = dict(status="PASS", strategy=decision["strategy"], generation=plan.generation,
                  active_ranks=active, source_iteration=decision["source_iteration"],
                  rollback_samples=decision["rollback_samples"])
    migration.write_json(root / "result.json", result)
    return result
