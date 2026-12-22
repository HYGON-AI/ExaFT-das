# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""CAR decision publication; all candidate logic belongs to registered strategies."""
from . import car
from .recovery_execution import decode_plan
from .recovery_state import SnapshotState, commit_iteration
from .recovery_strategy import RecoveryContext, RecoveryPlan


def recovery_decision(root, plan, model):
    runtime = SnapshotState(root, plan, model)
    context = RecoveryContext(runtime.target, runtime.completed, "samples", runtime=runtime)
    decision = car.select_recovery(context, registry=model.registry)
    result = decision.plan.to_dict()
    result.update(context=decision.context, costs_seconds=decision.costs_seconds, rejected=decision.rejected)
    validate_decision(result, plan, registry=model.registry)
    return result


def validate_decision(decision, plan, registry=None):
    return decode_plan(decision, plan, registry)


def worker_action(decision, original_rank, incarnation):
    recovery = RecoveryPlan.from_dict(decision)
    if original_rank not in recovery.active_ranks:
        return "retire"
    if original_rank in recovery.restart_ranks and incarnation == 0:
        return "restart"
    return "restore" if incarnation else "resume"
