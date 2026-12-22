# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Committed recovery facts shared by strategy and execution adapters."""
from dataclasses import replace
from functools import cached_property
from pathlib import Path

from . import migration
from .recovery_strategy import RecoveryPlan


def commit_iteration(root, plan, iteration):
    directory = Path(root) / f"iteration.{iteration}"
    names = [directory / f"snapshot.{r}.json" for r in range(plan.world_size)]
    if not all(path.exists() for path in names):
        return None
    records = [migration.read_json(path) for path in names]
    if not all(record["state_complete"] for record in records):
        raise ValueError("CAR requires complete model, optimizer, scheduler and RNG state")
    targets = {record["target_samples"] for record in records}
    if len(targets) != 1 or not 0 <= records[0]["consumed_train_samples"] <= records[0]["target_samples"]:
        raise ValueError("CAR training progress/target differs across ranks")
    manifest = migration.commit_snapshot(directory, replace(plan, iteration=iteration))
    latest = Path(root) / "car.latest.json"
    if not latest.exists() or migration.read_json(latest)["iteration"] < iteration:
        migration.write_json(latest, {"generation": plan.generation, "iteration": iteration})
    return manifest


def _valid_state(root, plan, iteration, ranks):
    directory = Path(root) / f"iteration.{iteration}"
    try:
        manifest = migration.read_json(directory / "committed.json")
        topology = manifest["ranks"][0]["topology"]
        for rank in ranks:
            if not manifest["ranks"][rank]["state_complete"]:
                return False
            migration.validate_snapshot(directory, replace(plan, iteration=iteration), rank, topology)
    except (FileNotFoundError, ValueError, KeyError, IndexError, TypeError):
        return False
    return True


def _spares_ready(root, plan):
    for rank in plan.victims:
        path = Path(root) / f"resource.{rank}.json"
        if not path.exists():
            return False
        resource = migration.read_json(path)
        original = migration.read_json(Path(root) / f"ready.{rank}.json")
        if not resource.get("joinable") or resource.get("fingerprint") != original["fingerprint"]:
            return False
    return True


class SnapshotState:
    def __init__(self, root, plan, model):
        self.root, self.plan, self.model = Path(root), plan, model
        latest = migration.read_json(self.root / "car.latest.json")
        if latest["generation"] != plan.generation or latest["iteration"] < plan.iteration:
            raise ValueError("CAR committed generation is stale")
        self.iteration = latest["iteration"]
        self.ranks = tuple(range(plan.world_size))
        self.records = migration.read_json(
            self.root / f"iteration.{self.iteration}/committed.json")["ranks"]
        self.topology = self.records[0]["topology"]
        self.completed = self.records[0]["consumed_train_samples"]
        self.target = self.records[0]["target_samples"]
        if self.completed >= self.target:
            raise ValueError("CAR received a failure after the workload was completed")

    @cached_property
    def spares_ready(self):
        return _spares_ready(self.root, self.plan)

    def valid_state(self, iteration, ranks):
        return _valid_state(self.root, self.plan, iteration, ranks)

    def size(self, iteration, ranks):
        paths = [self.root / f"iteration.{iteration}/snapshot.{rank}.pt" for rank in ranks]
        return sum(path.stat().st_size for path in paths if path.exists())

    def build_plan(self, name, *, active_ranks, source_iteration, topology,
                   rollback_samples=0, restart_ranks=(), launch_ranks=(), argv_overrides=None):
        return RecoveryPlan(
            strategy=name, generation=self.plan.generation, failed_ranks=self.plan.victims,
            active_ranks=tuple(active_ranks), source_iteration=source_iteration,
            completed_samples=self.completed, remaining_samples=self.target - self.completed,
            rollback_samples=rollback_samples, original_topology=self.topology, topology=topology,
            restart_ranks=tuple(restart_ranks), launch_ranks=tuple(launch_ranks),
            argv_overrides=dict(argv_overrides or {}))
