"""Paper section 5: feasibility filtering followed by remaining-time minimization.

This policy has no device, process, or training side effects. The recovery
adapter must supply verified candidate facts for the current fault generation;
in particular, a complete replica includes its model and optimizer shards and
preserves non-shrinkable model-parallel dependencies. Configuration identifiers
must describe the resulting topology and workload, not just the world size.

All work/progress values use the same unit (e.g. samples or tokens). Throughput
is measured in that unit per second. Iterations are only a valid unit when work
per iteration is unchanged across candidates. Bypass/migration state must be at
the latest committed progress; an older snapshot is not zero-rollback recovery.
"""

from dataclasses import dataclass
from math import isfinite
from typing import Optional


@dataclass(frozen=True)
class CheckpointCandidate:
    complete: bool
    compatible: bool
    resources_available: bool
    saved_work: Optional[float]
    configuration: str


@dataclass(frozen=True)
class BypassCandidate:
    topology_valid: bool
    complete_replicas: bool
    recoverable_work: Optional[float]
    configuration: str


@dataclass(frozen=True)
class MigrationCandidate:
    spare_available: bool
    compatible: bool
    can_join: bool
    complete_state: bool
    recoverable_work: Optional[float]
    configuration: str


@dataclass(frozen=True)
class RecoveryContext:
    target_work: float
    completed_work: float
    work_unit: str
    checkpoint: Optional[CheckpointCandidate] = None
    bypass: Optional[BypassCandidate] = None
    migration: Optional[MigrationCandidate] = None


@dataclass(frozen=True)
class Throughput:
    work_per_second: float
    work_unit: str
    configuration: str


@dataclass(frozen=True)
class CheckpointCost:
    restart_seconds: float
    state_bytes: float
    bandwidth_bytes_per_second: float
    init_seconds: float
    throughput: Throughput


@dataclass(frozen=True)
class BypassCost:
    reconfigure_seconds: float
    adapt_seconds: float
    throughput: Throughput


@dataclass(frozen=True)
class MigrationCost:
    allocate_seconds: float
    state_bytes: float
    bandwidth_bytes_per_second: float
    join_seconds: float
    adapt_seconds: float
    throughput: Throughput


@dataclass(frozen=True)
class Decision:
    strategy: str
    costs_seconds: dict[str, float]
    rejected: dict[str, tuple[str, ...]]


def _number(name: str, value: float, positive: bool = False) -> float:
    if not isfinite(value) or value < 0 or (positive and value == 0):
        constraint = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be finite and {constraint}")
    return value


def _rejection_reasons(context: RecoveryContext) -> dict[str, tuple[str, ...]]:
    rejected = {}
    checks = {
        "checkpoint": ("complete", "compatible", "resources_available"),
        "bypass": ("topology_valid", "complete_replicas"),
        "migration": ("spare_available", "compatible", "can_join", "complete_state"),
    }
    for name, required in checks.items():
        candidate = getattr(context, name)
        if candidate is None:
            rejected[name] = ("candidate unavailable",)
            continue
        reasons = [f"{field} is not satisfied" for field in required
                   if not getattr(candidate, field)]
        if name == "checkpoint":
            saved = candidate.saved_work
            if saved is None or not isfinite(saved) or not 0 <= saved <= context.completed_work:
                reasons.append("checkpoint progress is unknown or outside committed progress")
        elif candidate.recoverable_work != context.completed_work:
            reasons.append("latest committed state is unavailable")
        if reasons:
            rejected[name] = tuple(reasons)
    return rejected


def select_recovery(
    context: RecoveryContext,
    *,
    checkpoint: Optional[CheckpointCost] = None,
    bypass: Optional[BypassCost] = None,
    migration: Optional[MigrationCost] = None,
) -> Decision:
    """Return one strategy; never execute recovery or invent missing estimates.

    A sole feasible strategy needs no profile (paper stage 1). With multiple
    candidates every feasible strategy must have a matching cost estimate.
    Engineering choices where the paper is silent: empty feasibility raises;
    exact ties use the stable order checkpoint, bypass, migration.
    """
    _number("target_work", context.target_work)
    _number("completed_work", context.completed_work)
    if context.completed_work > context.target_work:
        raise ValueError("completed_work exceeds target_work")
    if not context.work_unit.strip():
        raise ValueError("work_unit must be specified")

    estimates = {"checkpoint": checkpoint, "bypass": bypass, "migration": migration}
    rejected = _rejection_reasons(context)
    feasible = [name for name in estimates if name not in rejected]
    if not feasible:
        raise ValueError(f"no feasible CAR recovery strategy: {rejected}")
    for name in feasible:
        if not getattr(context, name).configuration.strip():
            raise ValueError(f"{name}: post-recovery configuration must be specified")
    if len(feasible) == 1:
        return Decision(feasible[0], {}, rejected)

    remaining = context.target_work - context.completed_work
    scores = {}
    for name in feasible:
        cost = estimates[name]
        if cost is None:
            raise ValueError(f"{name}: missing cost estimate for feasible strategy")
        candidate = getattr(context, name)
        rate = cost.throughput
        if rate.work_unit != context.work_unit or rate.configuration != candidate.configuration:
            raise ValueError(f"{name}: throughput unit/configuration does not match candidate")
        theta = _number(f"{name}.throughput", rate.work_per_second, positive=True)

        def nonnegative(field: str) -> float:
            return _number(f"{name}.{field}", getattr(cost, field))

        if name == "checkpoint":
            bandwidth = _number(f"{name}.bandwidth", cost.bandwidth_bytes_per_second, positive=True)
            lost = context.completed_work - candidate.saved_work
            score = (nonnegative("restart_seconds") + nonnegative("state_bytes") / bandwidth
                     + nonnegative("init_seconds") + (remaining + lost) / theta)
        elif name == "bypass":
            score = (nonnegative("reconfigure_seconds") + nonnegative("adapt_seconds")
                     + remaining / theta)
        else:
            bandwidth = _number(f"{name}.bandwidth", cost.bandwidth_bytes_per_second, positive=True)
            score = (nonnegative("allocate_seconds") + nonnegative("state_bytes") / bandwidth
                     + nonnegative("join_seconds") + nonnegative("adapt_seconds")
                     + remaining / theta)
        scores[name] = _number(f"{name}.total_seconds", score)
    return Decision(min(scores, key=scores.get), scores, rejected)
