# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Extension contract: a fourth policy uses the same selector and ERC plan."""
from dataclasses import replace
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from ftccl_megatron_patch.car import select_recovery
from ftccl_megatron_patch.recovery_strategy import (
    CostEstimate, Feasibility, RecoveryContext, RecoveryPlan, StrategyRegistry,
)
from ftccl_megatron_patch.recovery_strategies import register_defaults
from ftccl_megatron_patch.car_control import recovery_decision, validate_decision
from ftccl_megatron_patch.car_profile import CostModel
from test_car_control import fixture


class LocalRepairStrategy:
    """A test policy with its own cost, reusing ERC's replacement operation."""
    def is_feasible(self, context):
        runtime = context.runtime
        valid = runtime.spares_ready and runtime.valid_state(runtime.iteration, runtime.ranks)
        return Feasibility(() if valid else ("repair state or resource unavailable",))

    def estimate_cost(self, context):
        return CostEstimate(0.25, (context.target_work - context.completed_work) / 100)

    def build_plan(self, context):
        runtime = context.runtime
        return runtime.build_plan(
            "local-repair", active_ranks=runtime.ranks, source_iteration=runtime.iteration,
            topology=runtime.topology, launch_ranks=runtime.plan.victims)


def registry_with_repair():
    registry = StrategyRegistry()
    register_defaults(registry)
    registry.register_strategy("local-repair", LocalRepairStrategy())
    return registry


def test_fourth_strategy_selected_and_plan_accepted_by_erc(tmp_path):
    fault, original = fixture(tmp_path)
    registry = registry_with_repair()
    model = CostModel(original.to_dict(), registry=registry)
    result = recovery_decision(tmp_path, fault, model)
    assert result["strategy"] == "local-repair"
    assert result["costs_seconds"] == {
        "checkpoint": 34, "bypass": 9, "migration": 17, "local-repair": 0.53,
    }
    recovery = validate_decision(result, fault, registry)
    assert recovery.active_ranks == (0, 1, 2, 3)
    assert recovery.launch_ranks == (3,)
    assert recovery.restart_ranks == ()
    assert RecoveryPlan.from_dict(recovery.to_dict()) == recovery


class RecordingStrategy:
    def __init__(self, name, events, allowed=True, cost=1):
        self.name, self.events, self.allowed, self.cost = name, events, allowed, cost

    def is_feasible(self, context):
        self.events.append((self.name, "feasible"))
        return Feasibility(() if self.allowed else ("unavailable",))

    def estimate_cost(self, context):
        self.events.append((self.name, "cost"))
        return CostEstimate(self.cost, 0)

    def build_plan(self, context):
        self.events.append((self.name, "plan"))
        return RecoveryPlan(self.name)


def test_filter_before_cost_and_build_only_winning_plan():
    events, registry = [], StrategyRegistry()
    for name, allowed, cost in (("excluded", False, 0), ("slow", True, 3), ("fast", True, 1)):
        registry.register_strategy(name, RecordingStrategy(name, events, allowed, cost))
    result = select_recovery(RecoveryContext(10, 2, "samples"), registry=registry)
    assert result.strategy == "fast"
    assert events == [
        ("excluded", "feasible"), ("slow", "feasible"), ("fast", "feasible"),
        ("slow", "cost"), ("fast", "cost"), ("fast", "plan"),
    ]


def test_duplicate_names_and_incomplete_implementations_are_rejected():
    registry = StrategyRegistry()
    registry.register_strategy("one", RecordingStrategy("one", []))
    with pytest.raises(ValueError, match="already registered"):
        registry.register_strategy("one", RecordingStrategy("one", []))
    with pytest.raises(TypeError, match="is_feasible"):
        registry.register_strategy("incomplete", object())


def test_public_registration_is_used_by_default_selector(monkeypatch):
    from ftccl_megatron_patch import recovery_strategy
    registry = StrategyRegistry()
    monkeypatch.setattr(recovery_strategy, "_registry", registry)
    monkeypatch.setattr(recovery_strategy, "_initialized", True)
    recovery_strategy.register_strategy("extension", RecordingStrategy("extension", []))
    result = select_recovery(RecoveryContext(10, 2, "samples"))
    assert result.strategy == result.plan.strategy == "extension"
    assert result.costs_seconds == {}


@pytest.mark.parametrize("cost", [-1, float("inf"), float("nan")])
def test_custom_strategy_cost_is_validated(cost):
    registry = StrategyRegistry()
    registry.register_strategy("one", RecordingStrategy("one", [], cost=cost))
    registry.register_strategy("two", RecordingStrategy("two", []))
    with pytest.raises(ValueError):
        select_recovery(RecoveryContext(10, 2, "samples"), registry=registry)


def test_plan_rejects_missing_replacement_for_active_failed_rank(tmp_path):
    fault, model = fixture(tmp_path)
    registry = registry_with_repair()
    result = recovery_decision(tmp_path, fault, CostModel(model.to_dict(), registry=registry))
    recovery = RecoveryPlan.from_dict(result)
    with pytest.raises(ValueError, match="worker operations"):
        validate_decision(replace(recovery, launch_ranks=()).to_dict(), fault, registry)
