# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Plan a fresh communication group around a confirmed Bridge checkpoint."""

from dataclasses import dataclass

from ...recovery_strategy import Feasibility, RecoveryPlan


@dataclass(frozen=True)
class Fault:
    job: str
    generation: int
    rank: int
    host: str
    device: int
    pid: int
    status: int


class WarmStandby:
    name = "Warm_Standby"

    def is_feasible(self, context):
        event = context.fault
        reasons = []
        if (event.job != context.job or event.generation != 0 or event.status == 0
                or event.pid <= 0 or event.rank not in range(len(context.workers))
                or context.workers[event.rank] != (event.host, event.device)):
            reasons.append("unmatched worker exit")
        if event.rank not in context.spares:
            reasons.append("failed rank has no assigned spare")
        if context.prewarm and event.rank not in context.ready:
            reasons.append("assigned standby is unavailable")
        source = context.source
        if (source.get("job") != context.job or source.get("generation") != event.generation
                or source.get("world") != len(context.workers) or source.get("step", 0) <= 0):
            reasons.append("missing committed checkpoint for this job and generation")
        return Feasibility(tuple(reasons))

    def estimate_cost(self, context):
        # Explicit selection has no implicit cost estimate or CAR registration.
        return context.estimates[self.name]

    def build_plan(self, context):
        check = self.is_feasible(context)
        if not check.feasible:
            raise ValueError(", ".join(check.reasons))
        event = context.fault
        ranks = tuple(range(len(context.workers)))
        topology = {"world_size": len(ranks)}
        activate = (event.rank,) if context.prewarm else ()
        survivors = tuple(rank for rank in ranks if rank != event.rank)
        return RecoveryPlan(
            strategy=self.name, generation=event.generation + 1, failed_ranks=(event.rank,),
            active_ranks=ranks, source_iteration=context.source["step"],
            completed_samples=context.source["samples"],
            topology=topology, original_topology=topology,
            restart_ranks=(),
            launch_ranks=() if context.prewarm else (event.rank,),
            activate_ranks=activate,
            rejoin_ranks=survivors,
        )
