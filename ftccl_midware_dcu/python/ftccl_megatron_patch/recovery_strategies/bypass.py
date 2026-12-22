# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Complete-replica bypass feasibility, paper cost and survivor plan."""
from dataclasses import dataclass
from typing import Optional

from ..car_profile import configuration_id
from ..recovery_strategy import CostEstimate, RecoveryPlan, Throughput, number
from ..recovery_topology import survivor_plan
from .common import ProfileSpec, SnapshotStrategy, feasible


@dataclass(frozen=True)
class BypassCandidate:
    topology_valid: bool
    complete_replicas: bool
    recoverable_work: Optional[float]
    configuration: str


@dataclass(frozen=True)
class BypassCost:
    reconfigure_seconds: float
    adapt_seconds: float
    throughput: Throughput

def recovered_topology(plan, topology):
    forward = survivor_plan(plan, topology)
    result = dict(topology, world_size=forward.new_world_size,
                  num_distributed_optimizer_instances=forward.new_num_distributed_optimizer_instances)
    return forward, result


def observe(root, decision, restored, launch_seconds):
    return dict(reconfigure_seconds=max(r["reconfigure_seconds"] + r["join_seconds"] + r["init_seconds"] for r in restored),
                adapt_seconds=max(r["load_seconds"] + r["adapt_seconds"] for r in restored))


class BypassStrategy(SnapshotStrategy):
    name = "bypass"
    profile = ProfileSpec(BypassCost, ("reconfigure_seconds", "adapt_seconds"), False, observe)

    def prepare(self, runtime):
        forward = None
        topology = runtime.topology
        try:
            forward, topology = recovered_topology(runtime.plan, topology)
        except ValueError:
            pass
        valid = forward is not None and runtime.valid_state(runtime.iteration, forward.active_ranks)
        return BypassCandidate(forward is not None, valid, runtime.completed if valid else None,
                               configuration_id(topology))

    def is_feasible(self, context):
        return feasible(context, self.candidate(context), self.name, ("topology_valid", "complete_replicas"))

    def estimate_cost(self, context):
        topology = recovered_topology(context.runtime.plan, context.runtime.topology)[1] if context.runtime else None
        cost, rate = self.inputs(context, topology)
        return CostEstimate(number("reconfigure_seconds", cost.reconfigure_seconds)
                            + number("adapt_seconds", cost.adapt_seconds),
                            (context.target_work - context.completed_work) / rate)

    def build_plan(self, context):
        runtime = context.runtime
        if runtime is None:
            return RecoveryPlan(self.name)
        forward, topology = recovered_topology(runtime.plan, runtime.topology)
        return runtime.build_plan(
            self.name, active_ranks=forward.active_ranks, source_iteration=runtime.iteration,
            topology=topology, argv_overrides={
                "--num-distributed-optimizer-instances": str(topology["num_distributed_optimizer_instances"])})
