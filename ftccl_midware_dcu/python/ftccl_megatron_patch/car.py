# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""CAR selection over registered strategies; execution belongs to ERC."""
from dataclasses import asdict, dataclass, is_dataclass, replace

from .recovery_strategy import (
    CostEstimate, RecoveryContext, RecoveryPlan, Throughput, default_registry, number, register_strategy,
)
# Public type aliases retained for existing callers.
from .recovery_strategies.checkpoint import CheckpointCandidate, CheckpointCost
from .recovery_strategies.bypass import BypassCandidate, BypassCost
from .recovery_strategies.migration import MigrationCandidate, MigrationCost


@dataclass(frozen=True)
class Decision:
    strategy: str
    costs_seconds: dict[str, float]
    rejected: dict[str, tuple[str, ...]]
    plan: RecoveryPlan
    context: dict


def select_recovery(context: RecoveryContext, *, registry=None, **estimates) -> Decision:
    """Filter registered strategies, minimize completion time, build one plan.

    A sole feasible strategy needs no measurements. Exact ties follow registration
    order. Optional named estimates retain the existing numerical-policy API.
    """
    registry = default_registry() if registry is None else registry
    context = replace(context, estimates=dict(context.estimates, **estimates))
    number("target_work", context.target_work)
    number("completed_work", context.completed_work)
    if context.completed_work > context.target_work:
        raise ValueError("completed_work exceeds target_work")
    if not context.work_unit.strip():
        raise ValueError("work_unit must be specified")
    feasible, rejected = {}, {}
    for name, strategy in registry.items():
        result = strategy.is_feasible(context)
        if result.feasible:
            feasible[name] = strategy
        else:
            rejected[name] = result.reasons
    if not feasible:
        raise ValueError(f"no feasible CAR recovery strategy: {rejected}")
    scores = {}
    if len(feasible) > 1:
        for name, strategy in feasible.items():
            cost = strategy.estimate_cost(context)
            number(f"{name}.recovery_seconds", cost.recovery_seconds)
            number(f"{name}.remaining_seconds", cost.remaining_seconds)
            scores[name] = number(f"{name}.total_seconds", cost.total_seconds)
        selected = min(scores, key=scores.get)
    else:
        selected = next(iter(feasible))
    plan = feasible[selected].build_plan(context)
    if not isinstance(plan, RecoveryPlan) or plan.strategy != selected:
        raise ValueError(f"{selected}: strategy returned an inconsistent RecoveryPlan")
    audit = dict(target_work=context.target_work, completed_work=context.completed_work, work_unit=context.work_unit)
    audit.update({name: asdict(value) if is_dataclass(value) else value
                  for name, value in context.candidates.items()})
    return Decision(selected, scores, rejected, plan, audit)
