# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Exercise reports, exposure reconciliation, and as-of risk validity."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import unittest

FTC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FTC / "python/ftccl_megatron_patch/recovery_strategies/Dynamic_Checkpoint"))
from risk_model import (
    NodeCalibration,
    NodeExposure,
    NodeIncident,
    adjusted_node_rate,
    aggregate_task_rate,
    explicit_task_rate,
    historical_task_rate,
    pooled_node_base_rate,
)


T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
T1 = T0 + timedelta(hours=1)
T2 = T0 + timedelta(hours=2)
T3 = T0 + timedelta(hours=3)


class RiskModelTest(unittest.TestCase):
    def test_synthetic_report(self):
        report = json.loads((FTC / "experiments/dynamic_checkpoint/historical_faults.json").read_text())
        self.assertEqual(sum(task["fault_count"] for task in report["tasks"]), 20)
        totals = dict.fromkeys(report["categories"], 0)
        for task, expected in zip(report["tasks"], (1 / 120, 1 / 40, 1 / 10)):
            self.assertEqual(set(task["counts"]), set(totals))
            self.assertEqual(sum(task["counts"].values()), task["fault_count"])
            for category, count in task["counts"].items():
                totals[category] += count
            rate = historical_task_rate(task["fault_count"], task["days"] * 24, source=report["source"])
            self.assertEqual(rate.scope, "task_event")
            self.assertTrue(rate.valid)
            self.assertAlmostEqual(rate.rate, expected, places=8)
            self.assertAlmostEqual(1 / rate.rate, task["report_mtbf_hours"], delta=0.1)
        self.assertEqual(totals, dict(dcu=4, server=2, network=4, software=6,
                                      scheduling_facility=1, storage=3))

    def test_confirmed_node_exposure_includes_zero_event_nodes(self):
        exposure = [NodeExposure("a", T0, T1, T1), NodeExposure("a", T0, T2, T2),
                    NodeExposure("b", T0, T2, T2), NodeExposure("future", T0, T3, T3)]
        event = NodeIncident("job:1", "a", T0, T0, T1, True, True)
        duplicate = NodeIncident("job:1", "a", T0, T1, T1, True, True)
        shared = NodeIncident("job:2", "b", T1, T1, T1, False, True)
        rate = pooled_node_base_rate(exposure, [event, duplicate, shared], as_of=T2,
                                     source="fixture", coverage_confirmed=True)
        self.assertEqual((rate.events, rate.exposure_hours, rate.rate), (1, 4, 0.25))
        partial = aggregate_task_rate({"a": rate, "b": rate})
        self.assertEqual((partial.scope, partial.rate), ("task_independent_node_rollback", 0.5))
        self.assertAlmostEqual(aggregate_task_rate({"a": rate, "b": rate}, shared_rollback_per_hour=0.1).rate, 0.6)

    def test_unknown_and_future_labels_remain_unavailable(self):
        exposures = [NodeExposure("a", T0, T1, T1)]
        event = NodeIncident("job:1", "a", T0, T0, T2, True, True)
        rate = pooled_node_base_rate(exposures, [event], as_of=T1, source="fixture", coverage_confirmed=True)
        self.assertFalse(rate.valid)
        self.assertFalse(pooled_node_base_rate(exposures, [], as_of=T2, source="fixture").valid)
        self.assertEqual(pooled_node_base_rate(exposures, [event], as_of=T2, source="fixture",
                                              coverage_confirmed=True).rate, 1)

    def test_future_score_or_coefficients_do_not_enter_prediction(self):
        calibration = NodeCalibration(0.1, 0.0, {"temperature": 0.0}, T0, T1, "fixture")
        arguments = dict(normalized_score=0.2, features={"temperature": 1}, score_at=T1, features_at=T1)
        self.assertFalse(adjusted_node_rate(calibration, **arguments, as_of=T0).valid)
        self.assertFalse(adjusted_node_rate(None, **arguments, as_of=T2).valid)
        self.assertAlmostEqual(adjusted_node_rate(calibration, **arguments, as_of=T2).rate, 0.1)
        self.assertTrue(explicit_task_rate(0, scope="task_rollback").valid)


if __name__ == "__main__":
    unittest.main()
