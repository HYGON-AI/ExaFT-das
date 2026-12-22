# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
import sys
import unittest
from dataclasses import replace
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from ftccl_megatron_patch.car import (
    BypassCandidate,
    BypassCost,
    CheckpointCandidate,
    CheckpointCost,
    MigrationCandidate,
    MigrationCost,
    RecoveryContext,
    Throughput,
    select_recovery,
)


class CarTest(unittest.TestCase):
    def setUp(self):
        self.context = RecoveryContext(
            target_work=1000,
            completed_work=200,
            work_unit="samples",
            checkpoint=CheckpointCandidate(
                complete=True, compatible=True, resources_available=True,
                saved_work=100, configuration="original",
            ),
            bypass=BypassCandidate(
                topology_valid=True, complete_replicas=True,
                recoverable_work=200, configuration="shrunk",
            ),
            migration=MigrationCandidate(
                spare_available=True, compatible=True, can_join=True,
                complete_state=True, recoverable_work=200,
                configuration="replacement",
            ),
        )
        self.costs = dict(
            checkpoint=CheckpointCost(
                restart_seconds=10, state_bytes=100, bandwidth_bytes_per_second=10,
                init_seconds=5, throughput=Throughput(2, "samples", "original"),
            ),
            bypass=BypassCost(
                reconfigure_seconds=2, adapt_seconds=3,
                throughput=Throughput(1, "samples", "shrunk"),
            ),
            migration=MigrationCost(
                allocate_seconds=4, state_bytes=200, bandwidth_bytes_per_second=20,
                join_seconds=6, adapt_seconds=5,
                throughput=Throughput(2, "samples", "replacement"),
            ),
        )

    def test_three_paper_costs_include_checkpoint_replay_only(self):
        decision = select_recovery(self.context, **self.costs)
        self.assertEqual(decision.strategy, "migration")
        self.assertEqual(decision.costs_seconds,
                         {"checkpoint": 475, "bypass": 805, "migration": 425})

    def test_checkpoint_can_win(self):
        self.costs["checkpoint"] = replace(
            self.costs["checkpoint"], throughput=Throughput(4, "samples", "original"))
        self.assertEqual(select_recovery(self.context, **self.costs).strategy, "checkpoint")

    def test_short_tail_can_favor_bypass_without_a_fixed_threshold(self):
        context = replace(self.context, target_work=201)
        decision = select_recovery(context, **self.costs)
        self.assertEqual(decision.strategy, "bypass")
        self.assertEqual(decision.costs_seconds,
                         {"checkpoint": 75.5, "bypass": 6, "migration": 25.5})

    def test_checkpoint_requires_full_compatible_state_and_resources(self):
        for field in ("complete", "compatible", "resources_available"):
            with self.subTest(field=field):
                context = replace(self.context, checkpoint=replace(
                    self.context.checkpoint, **{field: False}))
                result = select_recovery(context, **self.costs)
                self.assertNotIn("checkpoint", result.costs_seconds)
                self.assertIn("checkpoint", result.rejected)

    def test_bypass_requires_supported_topology_and_complete_replicas(self):
        for field in ("topology_valid", "complete_replicas"):
            with self.subTest(field=field):
                context = replace(self.context, bypass=replace(
                    self.context.bypass, **{field: False}))
                self.assertIn("bypass", select_recovery(context, **self.costs).rejected)

    def test_migration_requires_compatible_joinable_spare_and_full_state(self):
        for field in ("spare_available", "compatible", "can_join", "complete_state"):
            with self.subTest(field=field):
                context = replace(self.context, migration=replace(
                    self.context.migration, **{field: False}))
                self.assertIn("migration", select_recovery(context, **self.costs).rejected)

    def test_in_place_strategies_require_latest_committed_state(self):
        for name in ("bypass", "migration"):
            for progress in (None, 199, 201):
                with self.subTest(strategy=name, progress=progress):
                    context = replace(self.context, **{name: replace(
                        getattr(self.context, name), recoverable_work=progress)})
                    self.assertIn(name, select_recovery(context, **self.costs).rejected)

    def test_checkpoint_rejects_unknown_or_future_progress(self):
        for progress in (None, -1, 201, float("nan"), float("inf")):
            with self.subTest(progress=progress):
                context = replace(self.context, checkpoint=replace(
                    self.context.checkpoint, saved_work=progress))
                self.assertIn("checkpoint", select_recovery(context, **self.costs).rejected)

    def test_single_feasible_candidate_needs_no_cost_measurements(self):
        for name in ("checkpoint", "bypass", "migration"):
            with self.subTest(strategy=name):
                context = replace(self.context, **{
                    other: None for other in self.costs if other != name})
                result = select_recovery(context)
                self.assertEqual(result.strategy, name)
                self.assertEqual(result.costs_seconds, {})
                self.assertEqual(set(result.rejected), set(self.costs) - {name})

    def test_empty_feasible_set_fails_without_a_fallback(self):
        context = replace(self.context, checkpoint=None, bypass=None, migration=None)
        with self.assertRaisesRegex(ValueError, "no feasible"):
            select_recovery(context)

    def test_missing_estimate_is_not_treated_as_infeasibility(self):
        for name in self.costs:
            with self.subTest(strategy=name):
                costs = dict(self.costs, **{name: None})
                with self.assertRaisesRegex(ValueError, name):
                    select_recovery(self.context, **costs)

    def test_infeasible_candidate_does_not_require_or_validate_cost(self):
        context = replace(self.context, checkpoint=None)
        costs = dict(self.costs, checkpoint=replace(
            self.costs["checkpoint"], bandwidth_bytes_per_second=0))
        self.assertEqual(select_recovery(context, **costs).strategy, "migration")

    def test_equal_costs_use_stable_candidate_order(self):
        costs = dict(self.costs, migration=replace(self.costs["migration"], allocate_seconds=54))
        self.assertEqual(select_recovery(self.context, **costs).strategy, "checkpoint")

    def test_throughput_must_match_work_unit_and_post_recovery_configuration(self):
        for name, cost in self.costs.items():
            for field, value in (("work_unit", "iterations"), ("configuration", "unmeasured")):
                with self.subTest(strategy=name, field=field):
                    costs = dict(self.costs, **{name: replace(
                        cost, throughput=replace(cost.throughput, **{field: value}))})
                    with self.assertRaisesRegex(ValueError, name):
                        select_recovery(self.context, **costs)

    def test_rejects_nonpositive_or_nonfinite_throughput(self):
        for name, cost in self.costs.items():
            for value in (0, -1, float("nan"), float("inf")):
                with self.subTest(strategy=name, value=value):
                    costs = dict(self.costs, **{name: replace(
                        cost, throughput=replace(cost.throughput, work_per_second=value))})
                    with self.assertRaises(ValueError):
                        select_recovery(self.context, **costs)

    def test_rejects_invalid_bandwidth_state_sizes_and_phase_latencies(self):
        fields = {
            "checkpoint": ("restart_seconds", "init_seconds", "state_bytes", "bandwidth_bytes_per_second"),
            "bypass": ("reconfigure_seconds", "adapt_seconds"),
            "migration": ("allocate_seconds", "join_seconds", "adapt_seconds", "state_bytes", "bandwidth_bytes_per_second"),
        }
        for name, names in fields.items():
            for field in names:
                for value in (-1, float("nan"), float("inf")):
                    with self.subTest(strategy=name, field=field, value=value):
                        costs = dict(self.costs, **{name: replace(self.costs[name], **{field: value})})
                        with self.assertRaises(ValueError):
                            select_recovery(self.context, **costs)
        for name in ("checkpoint", "migration"):
            costs = dict(self.costs, **{name: replace(
                self.costs[name], bandwidth_bytes_per_second=0)})
            with self.assertRaises(ValueError):
                select_recovery(self.context, **costs)

    def test_rejects_invalid_training_progress(self):
        for field in ("target_work", "completed_work"):
            for value in (-1, float("nan"), float("inf")):
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        select_recovery(replace(self.context, **{field: value}), **self.costs)
        with self.assertRaises(ValueError):
            select_recovery(replace(self.context, completed_work=1001), **self.costs)

    def test_rejects_missing_unit_or_configuration(self):
        with self.assertRaises(ValueError):
            select_recovery(replace(self.context, work_unit=""), **self.costs)
        context = replace(self.context, bypass=replace(self.context.bypass, configuration=""))
        with self.assertRaises(ValueError):
            select_recovery(context, **self.costs)

    def test_overflow_cannot_silently_choose_a_strategy(self):
        costs = dict(self.costs, bypass=replace(
            self.costs["bypass"], throughput=Throughput(1e-320, "samples", "shrunk")))
        with self.assertRaises(ValueError):
            select_recovery(self.context, **costs)


if __name__ == "__main__":
    unittest.main()
