# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Checkpoint rollback feasibility, paper cost and restart plan."""
from dataclasses import dataclass
from typing import Optional

from .. import migration
from ..car_profile import configuration_id
from ..recovery_strategy import CostEstimate, RecoveryPlan, Throughput, number
from .common import ProfileSpec, SnapshotStrategy, feasible, transfer_bandwidth


@dataclass(frozen=True)
class CheckpointCandidate:
    complete: bool
    compatible: bool
    resources_available: bool
    saved_work: Optional[float]
    configuration: str


@dataclass(frozen=True)
class CheckpointCost:
    restart_seconds: float
    state_bytes: float
    bandwidth_bytes_per_second: float
    init_seconds: float
    throughput: Throughput


def observe(root, decision, restored, launch_seconds):
    phases = transfer_bandwidth(root, decision, restored)
    phases.update(restart_seconds=launch_seconds,
                  init_seconds=max(r["join_seconds"] + r["init_seconds"] + r["adapt_seconds"] for r in restored))
    return phases


class CheckpointStrategy(SnapshotStrategy):
    name = "checkpoint"
    profile = ProfileSpec(CheckpointCost,
                          ("restart_seconds", "bandwidth_bytes_per_second", "init_seconds"), True, observe)

    def prepare(self, runtime):
        valid = runtime.valid_state(runtime.plan.iteration, runtime.ranks)
        saved_work = None
        if valid:
            try:
                records = migration.read_json(
                    runtime.root / f"iteration.{runtime.plan.iteration}/committed.json")["ranks"]
                saved = records[0]["consumed_train_samples"]
                valid = (records[0]["topology"] == runtime.topology
                         and isinstance(saved, (int, float)) and not isinstance(saved, bool)
                         and 0 <= saved <= runtime.completed
                         and all(r["consumed_train_samples"] == saved
                                 and r["target_samples"] == runtime.target for r in records))
                if valid:
                    saved_work = saved
            except (FileNotFoundError, ValueError, KeyError, IndexError, TypeError):
                valid = False
        return CheckpointCandidate(valid, valid, runtime.spares_ready, saved_work,
                                   configuration_id(runtime.topology))

    def is_feasible(self, context):
        return feasible(context, self.candidate(context), self.name,
                        ("complete", "compatible", "resources_available"), saved_progress=True)

    def estimate_cost(self, context):
        runtime = context.runtime
        cost, rate = self.inputs(context, runtime.topology if runtime else None,
                                runtime.size(runtime.plan.iteration, runtime.ranks) if runtime else None)
        recovery = (number("restart_seconds", cost.restart_seconds)
                    + number("state_bytes", cost.state_bytes)
                    / number("bandwidth", cost.bandwidth_bytes_per_second, positive=True)
                    + number("init_seconds", cost.init_seconds))
        remaining = context.target_work - context.completed_work
        lost = context.completed_work - self.candidate(context).saved_work
        return CostEstimate(recovery, (remaining + lost) / rate)

    def build_plan(self, context):
        runtime = context.runtime
        if runtime is None:
            return RecoveryPlan(self.name)
        return runtime.build_plan(
            self.name, active_ranks=runtime.ranks, source_iteration=runtime.plan.iteration,
            topology=runtime.topology, rollback_samples=runtime.completed - self.candidate(context).saved_work,
            restart_ranks=runtime.ranks, launch_ranks=runtime.ranks)
