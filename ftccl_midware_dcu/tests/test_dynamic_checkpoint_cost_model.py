# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Synthetic correctness cases for the offline Cost Model."""

from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint.cost_model import (
    Inputs,
    NodeMemory,
    PendingSave,
    Timing,
    inputs_from_profile,
    predict,
    InsufficientProfile,
    solve,
)
from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint.risk_model import (
    explicit_task_rate,
    historical_task_rate,
)


def zero_risk():
    return explicit_task_rate(0, scope="task_rollback")


def workload(*, writes=((0, 4),), delta=0.5, current=0, durable=0):
    return Inputs(
        Timing(tau=1, delta_bg=delta, foreground=0, reuse_gate=0, submit_gate=0,
               queue_wait=0, writes=writes, publish=0, poll=0),
        {"node": NodeMemory(100, {"shm:a": 40}, {"shm:a": 40}, {"bytes:a": 5})},
        current_step=current, durable_step=durable, last_save_step=current,
    )


def captured_events():
    """Synthetic one-rank schema-2 events with a known publish boundary."""
    rows = []
    second = 1_000_000_000

    def add(kind, start=None, end=None, at=None, **fields):
        clocks = {name: int(value * second) for name, value in (("start", start), ("end", end), ("at", at))
                  if value is not None}
        rows.append(dict(event=kind, run="synthetic", generation=0, rank=0, host="node", world=1,
                         wall_ns=max(clocks.values(), default=0), **clocks, **fields))

    add("load", at=0, step=2)
    add("step", start=0, end=1, step=3, eligible=True)
    add("trigger", at=1, step=3, request="3", persistent=True)
    add("stage", start=1, end=1.5, request="3")
    add("submit", start=1.5, end=2, writer=True, preload=True, request="3")
    add("preload_begin", at=1.75, request="3")
    add("preload_end", start=1.75, end=2, ok=True, request="3")
    add("write_begin", at=2, request="3")
    add("foreground", start=1, end=2, ok=True, request="3")
    add("memory", at=2, request="3", shm={"shm:x": 50}, request_buffers={"shm:x": 50},
        inflight={"shm:x": 50}, observed=True, budget_bytes=50)
    add("finalize", start=2, end=2.125, scope="poll", completed=[])
    add("step", start=2.125, end=3.625, step=4, eligible=True)
    add("write_end", start=2, end=3.25, ok=True, request="3")
    add("publish_begin", at=3.75, request="3")
    add("commit", at=4, step=3, request="3", durable=True)
    add("finalize", start=3.625, end=4, scope="poll", completed=[0])
    return rows


class CostModelTest(unittest.TestCase):
    def test_candidate_wait_and_weighted_interference(self):
        result = predict(workload(), zero_risk(), 2, horizon_steps=4)
        self.assertEqual(result.p_background, 0.5)
        self.assertEqual(result.I, 0.25)
        self.assertEqual(result.B, 0.25)
        self.assertEqual(result.R, 0)
        self.assertEqual(result.J, 1.5)
        self.assertEqual(result.saves[1].reuse_wait, 1)
        self.assertTrue(result.feasible)

    def test_writes_only_advance_age_after_global_publish(self):
        inputs = replace(workload(current=3, durable=2),
                         pending=(PendingSave(3, ((-1.0, 0.5),), True),))
        # First step runs for 1.5 s, then publish consumes 0.5 s while age is 2.
        inputs = replace(inputs, timing=replace(inputs.timing, publish=0.5))
        result = predict(inputs, zero_risk(), 2, horizon_steps=2)
        self.assertEqual(result.current_step, 5)
        self.assertEqual(result.durable_step, 3)
        self.assertAlmostEqual(result.A_bar, (1.5 + 1.0 + 1.0) / 3.0)
        self.assertEqual(result.pending_peak, 1)

    def test_risk_units_and_explicit_event_scenario(self):
        inputs = workload(writes=(), delta=0)
        risk = historical_task_rate(1, 1, source="synthetic")
        self.assertEqual(solve(inputs, risk, 1, 2, horizon_steps=8).status, "invalid_risk")
        results = solve(inputs, risk, 1, 2, horizon_steps=8, historical_scenario=True)
        self.assertEqual(results.status, "ok")
        candidate = results.candidates[1]
        self.assertAlmostEqual(candidate.A_bar, 0.5)
        self.assertAlmostEqual(candidate.R, 0.5 / 3600)
        self.assertEqual(solve(inputs, replace(risk, unit="1/second"), 1, 2,
                               horizon_steps=8, historical_scenario=True).status, "invalid_risk")

    def test_memory_counts_only_new_unique_storages_per_node(self):
        inputs = workload()
        memory = {"node": inputs.memory["node"],
                  "node-two": NodeMemory(29, {"shm:b": 70}, {"shm:c": 25}, {"bytes:c": 5})}
        result = predict(replace(inputs, memory=memory), zero_risk(), 2, horizon_steps=4)
        self.assertEqual(result.memory, {"node": 5, "node-two": 30})
        self.assertFalse(result.feasible)
        memory["node-two"] = replace(memory["node-two"], budget_bytes=30)
        self.assertTrue(predict(replace(inputs, memory=memory), zero_risk(), 2,
                                horizon_steps=4).feasible)

    def test_native_preload_serializes_distinct_buffers(self):
        inputs = workload(delta=0)
        memory = {"node": NodeMemory(100, {}, {}, {"bytes:a": 5})}
        result = predict(replace(inputs, memory=memory), zero_risk(), 2, horizon_steps=6)
        self.assertTrue(result.feasible)
        self.assertEqual(result.saves[1].reuse_wait, 0)
        self.assertEqual(result.saves[1].queue_wait, 2)
        self.assertEqual(result.memory, {"node": 10})
        self.assertLessEqual(result.pending_peak, 2)

    def test_cicero_reduces_to_foreground_amortization_without_lag(self):
        inputs = workload(writes=(), delta=0)
        inputs = replace(inputs, timing=replace(inputs.timing, foreground=0.25))
        candidate = predict(inputs, zero_risk(), 5, horizon_steps=100)
        self.assertAlmostEqual(candidate.J, 1.0 + 0.25 / 5)
        self.assertEqual((candidate.B, candidate.I, candidate.R), (0, 0, 0))

    def test_cicero_single_buffer_service_time_matches_steady_wait(self):
        inputs = replace(workload(current=2, durable=0, delta=0),
                         pending=(PendingSave(2, ((0, 4),), True),))
        candidate = predict(inputs, zero_risk(), 2, horizon_steps=20)
        self.assertAlmostEqual(candidate.B, max(0, 4 / 2 - 1))

    def test_discrete_age_explains_cicero_continuous_time_difference(self):
        inputs = workload(writes=(), delta=0)
        rate = explicit_task_rate(0.36, scope="task_rollback")
        result = predict(inputs, rate, 20, horizon_steps=100)
        self.assertAlmostEqual(result.A_bar, 9.5)
        self.assertAlmostEqual(0.0001 * 20 / 2 - result.R, 0.00005)

    def test_zero_length_writer_run_does_not_mark_training_overlap(self):
        candidate = predict(workload(writes=((0.5, 0.5),)), zero_risk(), 2, horizon_steps=4)
        self.assertEqual(candidate.I, 0)

    def test_missing_unfeasible_and_high_rate_statuses(self):
        inputs = workload()
        self.assertEqual(solve(replace(inputs, durable_step=None), zero_risk(), 1, 1,
                               horizon_steps=2).status, "insufficient_data")
        no_budget = {"node": replace(inputs.memory["node"], budget_bytes=None)}
        self.assertEqual(solve(replace(inputs, memory=no_budget), zero_risk(), 1, 1,
                               horizon_steps=2).status, "insufficient_data")
        no_space = {"node": replace(inputs.memory["node"], budget_bytes=0)}
        result = solve(replace(inputs, memory=no_space), zero_risk(), 1, 1, horizon_steps=2)
        self.assertEqual(result.status, "no_feasible_interval")
        self.assertIsNone(result.f_optimal)
        high = solve(inputs, explicit_task_rate(3600, scope="task_rollback"),
                     1, 1, horizon_steps=2)
        self.assertIsNone(high.f_optimal)
        self.assertIn("first-order", high.candidates[0].reason[0])
        self.assertEqual(solve(inputs, zero_risk(), 2, 2, horizon_steps=4).f_optimal, 2)
        self.assertEqual(solve(inputs, zero_risk(), 0, 3, horizon_steps=4).status, "invalid_config")

    def test_profile_reader_uses_explicit_finalize_and_reports_missing_measurements(self):
        rows = captured_events()
        inputs = inputs_from_profile(rows)
        self.assertEqual((inputs.current_step, inputs.durable_step, inputs.last_save_step), (4, 3, 3))
        self.assertEqual((inputs.timing.tau, inputs.timing.delta_bg), (1, 0.5))
        self.assertEqual((inputs.timing.foreground, inputs.timing.queue_wait), (0.75, 0.25))
        self.assertEqual((inputs.timing.publish, inputs.timing.poll), (0.25, 0.125))
        incomplete = [row for row in rows if row["event"] not in ("finalize", "publish_begin")]
        with self.assertRaises(InsufficientProfile):
            inputs_from_profile(incomplete)

    def test_profile_reader_handles_written_but_unpublished_request(self):
        full = captured_events()
        cutoff = [row for row in full if row["wall_ns"] < 3_750_000_000]
        inputs = inputs_from_profile(cutoff, calibration_events=full)
        self.assertEqual(inputs.durable_step, 2)
        self.assertEqual(inputs.pending, (PendingSave(3, (), True),))

    def test_failed_current_write_does_not_get_a_forecast_commit(self):
        full = captured_events()
        cutoff = [row.copy() for row in full if row["wall_ns"] <= 3_250_000_000]
        failed = next(row for row in cutoff if row["event"] == "write_end")
        failed.update(ok=False, end=3_000_000_000, wall_ns=3_000_000_000)
        with self.assertRaisesRegex(InsufficientProfile, "failed"):
            inputs_from_profile(cutoff, calibration_events=full)

    def test_non_persistent_completion_does_not_advance_durability(self):
        inputs = workload(current=3, durable=2)
        # A local request that has already written can still be in the native queue.
        inputs = replace(inputs, pending=(PendingSave(3, (), True, durable=False),))
        outcome = predict(inputs, zero_risk(), 4, horizon_steps=4)
        self.assertEqual(outcome.durable_step, 2)
        self.assertEqual(outcome.commits, ())

    def test_non_persistent_checkpoint_does_not_become_a_pending_recovery_point(self):
        calibration = captured_events()
        snapshot = [row.copy() for row in calibration]
        next(row for row in snapshot if row["event"] == "trigger")["persistent"] = False
        next(row for row in snapshot if row["event"] == "commit")["durable"] = False
        inputs = inputs_from_profile(snapshot, calibration_events=calibration)
        self.assertEqual((inputs.durable_step, inputs.last_save_step, inputs.pending), (2, 2, ()))

    def test_changing_observed_cache_layout_does_not_imply_zero_new_allocation(self):
        old = captured_events()
        shifted = []
        for source in old:
            row = source.copy()
            if row["event"] == "load":
                continue
            for key in ("wall_ns", "at", "start", "end"):
                if key in row:
                    row[key] += 4_000_000_000
            if "step" in row:
                row["step"] += 2
            if "request" in row:
                row["request"] = "5"
            if row["event"] == "memory":
                row.update(shm={"shm:x": 50, "shm:y": 50}, inflight={"shm:y": 50},
                           request_buffers={"shm:y": 50}, budget_bytes=0)
            shifted.append(row)
        with self.assertRaisesRegex(InsufficientProfile, "layout"):
            inputs_from_profile(old + shifted)

    def test_intrinsic_queue_wait_excludes_overlapping_old_writer_service(self):
        from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint.cost_model import _submit_wait

        sec = 1_000_000_000
        current = {"submit": {"start": 4*sec, "end": 10*sec, "preload": True, "writer": True},
                   "foreground": {"start": 3*sec, "end": 10*sec, "ok": True},
                   "preload_begin": {"at": 9*sec}}
        older = {"preload_begin": {"at": 2*sec}, "write_end": {"start": 3*sec, "end": 7*sec, "ok": True}}
        self.assertEqual(_submit_wait(current, [older]), 2)

    def test_poll_window_only_calibrates_recently_observed_loop_cost(self):
        from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint.cost_model import _poll_seconds

        sec = 1_000_000_000
        rows = [{"rank": 0, "event": "finalize", "scope": "poll", "start": 0, "end": 3*sec},
                {"rank": 0, "event": "step", "step": 1, "start": 4*sec},
                {"rank": 0, "event": "finalize", "scope": "poll", "start": 6*sec, "end": 7*sec},
                {"rank": 0, "event": "step", "step": 2, "start": 8*sec}]
        self.assertEqual(_poll_seconds(rows, {0}, [], {0: []}, window=1, legacy_trace=False), (1, 1))


if __name__ == "__main__":
    unittest.main()
