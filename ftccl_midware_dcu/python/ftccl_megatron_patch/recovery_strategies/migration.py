# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Spare-rank migration feasibility, paper cost and replacement plan."""
from dataclasses import dataclass
from typing import Optional

from ..car_profile import configuration_id
from ..recovery_strategy import CostEstimate, RecoveryPlan, Throughput, number
from .common import ProfileSpec, SnapshotStrategy, feasible, transfer_bandwidth


@dataclass(frozen=True)
class MigrationCandidate:
    spare_available: bool
    compatible: bool
    can_join: bool
    complete_state: bool
    recoverable_work: Optional[float]
    configuration: str


@dataclass(frozen=True)
class MigrationCost:
    allocate_seconds: float
    state_bytes: float
    bandwidth_bytes_per_second: float
    join_seconds: float
    adapt_seconds: float
    throughput: Throughput


def observe(root, decision, restored, launch_seconds):
    transferred = [r for r in restored if r["rank"] in decision["failed_ranks"]]
    phases = transfer_bandwidth(root, decision, transferred)
    phases.update(
        allocate_seconds=launch_seconds,
        join_seconds=max(r["join_seconds"] + r["init_seconds"] + r["reconfigure_seconds"] for r in restored),
        adapt_seconds=max(r["adapt_seconds"] + (r["load_seconds"] if r["rank"] not in decision["failed_ranks"] else 0)
                          for r in restored))
    return phases


class MigrationStrategy(SnapshotStrategy):
    name = "migration"
    profile = ProfileSpec(MigrationCost,
                          ("allocate_seconds", "bandwidth_bytes_per_second", "join_seconds", "adapt_seconds"),
                          True, observe)

    def prepare(self, runtime):
        valid = runtime.valid_state(runtime.iteration, runtime.ranks)
        return MigrationCandidate(runtime.spares_ready, runtime.spares_ready, runtime.spares_ready,
                                  valid, runtime.completed if valid else None, configuration_id(runtime.topology))

    def is_feasible(self, context):
        return feasible(context, self.candidate(context), self.name,
                        ("spare_available", "compatible", "can_join", "complete_state"))

    def estimate_cost(self, context):
        runtime = context.runtime
        cost, rate = self.inputs(context, runtime.topology if runtime else None,
                                runtime.size(runtime.iteration, runtime.plan.victims) if runtime else None)
        recovery = (number("allocate_seconds", cost.allocate_seconds)
                    + number("state_bytes", cost.state_bytes)
                    / number("bandwidth", cost.bandwidth_bytes_per_second, positive=True)
                    + number("join_seconds", cost.join_seconds)
                    + number("adapt_seconds", cost.adapt_seconds))
        return CostEstimate(recovery, (context.target_work - context.completed_work) / rate)

    def build_plan(self, context):
        runtime = context.runtime
        if runtime is None:
            return RecoveryPlan(self.name)
        return runtime.build_plan(self.name, active_ranks=runtime.ranks, source_iteration=runtime.iteration,
                                  topology=runtime.topology, launch_ranks=runtime.plan.victims)
