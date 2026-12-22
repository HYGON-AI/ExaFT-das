# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Recovery strategy contract, shared plan and startup registry."""
from dataclasses import asdict, dataclass, field
from math import isfinite
from typing import Protocol


def number(name, value, positive=False):
    if not isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return value


@dataclass(frozen=True, init=False)
class RecoveryContext:
    target_work: float
    completed_work: float
    work_unit: str
    candidates: dict
    estimates: dict
    runtime: object

    def __init__(self, target_work, completed_work, work_unit, candidates=None,
                 estimates=None, runtime=None, **named_candidates):
        # Retain existing keyword callers while allowing arbitrary strategy names.
        values = dict(target_work=target_work, completed_work=completed_work,
                      work_unit=work_unit, candidates=dict(candidates or {}, **named_candidates),
                      estimates=dict(estimates or {}), runtime=runtime)
        for key, value in values.items():
            object.__setattr__(self, key, value)

    def __getattr__(self, name):
        try:
            return self.candidates[name]
        except KeyError:
            raise AttributeError(name) from None


@dataclass(frozen=True)
class Feasibility:
    reasons: tuple[str, ...] = ()

    @property
    def feasible(self):
        return not self.reasons


@dataclass(frozen=True)
class CostEstimate:
    recovery_seconds: float
    remaining_seconds: float

    @property
    def total_seconds(self):
        return self.recovery_seconds + self.remaining_seconds


@dataclass(frozen=True)
class Throughput:
    work_per_second: float
    work_unit: str
    configuration: str


@dataclass(frozen=True)
class RecoveryPlan:
    strategy: str
    generation: int = 0
    failed_ranks: tuple[int, ...] = ()
    active_ranks: tuple[int, ...] = ()
    source_iteration: int = 0
    completed_samples: float = 0
    remaining_samples: float = 0
    rollback_samples: float = 0
    original_topology: dict = field(default_factory=dict)
    topology: dict = field(default_factory=dict)
    restart_ranks: tuple[int, ...] = ()
    launch_ranks: tuple[int, ...] = ()
    argv_overrides: dict[str, str] = field(default_factory=dict)
    activate_ranks: tuple[int, ...] = ()
    rejoin_ranks: tuple[int, ...] = ()

    def to_dict(self):
        value = asdict(self)
        for key in ("activate_ranks", "rejoin_ranks"):
            if value[key]:
                value[key] = list(value[key])
            else:
                value.pop(key)  # Preserve the existing wire format.
        for key in ("failed_ranks", "active_ranks", "restart_ranks", "launch_ranks"):
            value[key] = list(value[key])
        return value

    @classmethod
    def from_dict(cls, value):
        optional = ("activate_ranks", "rejoin_ranks")
        fields = {name: value[name] for name in cls.__dataclass_fields__ if name not in optional}
        for name in optional:
            fields[name] = tuple(value.get(name, ()))
        for key in ("failed_ranks", "active_ranks", "restart_ranks", "launch_ranks"):
            fields[key] = tuple(fields[key])
        return cls(**fields)


class RecoveryStrategy(Protocol):
    def is_feasible(self, context: RecoveryContext) -> Feasibility: ...
    def estimate_cost(self, context: RecoveryContext) -> CostEstimate: ...
    def build_plan(self, context: RecoveryContext) -> RecoveryPlan: ...


class StrategyRegistry:
    def __init__(self):
        self._strategies = {}

    def register_strategy(self, name, strategy):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("strategy name must be nonempty")
        if name in self._strategies:
            raise ValueError(f"strategy already registered: {name}")
        for method in ("is_feasible", "estimate_cost", "build_plan"):
            if not callable(getattr(strategy, method, None)):
                raise TypeError(f"{name}: missing {method}")
        self._strategies[name] = strategy

    def items(self):
        # Selection uses one stable registration order, including exact ties.
        return tuple(self._strategies.items())

    def __getitem__(self, name):
        try:
            return self._strategies[name]
        except KeyError:
            raise ValueError(f"unknown CAR strategy: {name}") from None


_registry = StrategyRegistry()
_initialized = False


def default_registry():
    global _initialized
    if not _initialized:
        from .recovery_strategies import register_defaults
        register_defaults(_registry)
        _initialized = True
    return _registry


def register_strategy(name, strategy):
    default_registry().register_strategy(name, strategy)
