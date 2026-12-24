"""Control decisions and checkpoint-owned plan recovery without an accelerator."""

from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from exaft_megatron_patch.recovery_strategies.Dynamic_Checkpoint.controller import (
    BridgeControl, ControlConfig, Controller, ProfileWindow, bridge_hooks, read_risk,
)
from exaft_megatron_patch.recovery_strategies.Dynamic_Checkpoint.cost_model import Candidate, Solution
from exaft_megatron_patch.recovery_strategies.Dynamic_Checkpoint.recovery import (
    PLAN_FILE, read_checkpoint_plan, wait_for_checkpoint_files,
)
from test_dynamic_checkpoint_cost_model import captured_events


def settings(**changes):
    values = dict(evaluate_every_steps=2, window_steps=12, min_step_samples=1,
                  min_checkpoint_samples=1, max_profile_age_seconds=20, max_risk_age_seconds=10,
                  f_min=1, f_max=8, horizon_steps=16, min_shorten_steps=1,
                  min_extend_steps=1, shorten_cooldown_steps=4, extend_cooldown_steps=8,
                  shorten_confirmations=1, extend_confirmations=2, risk_jump_fraction=0.25,
                  coordinator_rank=0, coordination_timeout_seconds=10, rollback_rate_per_hour=0.0)
    return ControlConfig(**(values | changes))


def result(f, **changes):
    options = {"J": 0.1, "feasible": True} | changes
    return Solution("ok", f, (Candidate(f, **options),))


def accept(ctl, step, f, risk=0.1):
    decision = ctl.propose(step, risk, result(f))
    ctl.apply(decision.plan)
    return decision.reason


class ControllerTest(unittest.TestCase):
    def test_resize_uses_an_absolute_step_and_preserves_due_save(self):
        c = Controller(settings(shorten_cooldown_steps=0, extend_cooldown_steps=0,
                                extend_confirmations=1), initial_interval=4, start_step=0)
        self.assertEqual(accept(c, 2, 3), "shortened")
        self.assertEqual(c.plan.next_step, 3)
        self.assertEqual(accept(c, 3, 6), "extended")
        self.assertTrue(c.due(3))
        issued = c.trigger(3)
        self.assertEqual(c.plan.next_step, 9)
        self.assertFalse(c.due(3))
        self.assertEqual(c.pending, {3})
        accept(c, 4, 2)
        self.assertEqual(c.plan.next_step, 5)
        self.assertEqual(c.durable_step, 0)
        snapshot = c.commit(issued)
        self.assertEqual(snapshot["checkpoint_step"], 3)
        self.assertEqual(snapshot["plan"]["interval"], 6)
        self.assertEqual(c.plan.interval, 2)

    def test_cooldown_and_confirmation_are_asymmetric(self):
        c = Controller(settings(), initial_interval=4, start_step=0)
        self.assertEqual(accept(c, 2, 2), "cooldown")
        self.assertEqual(accept(c, 4, 2), "shortened")
        self.assertEqual(accept(c, 8, 6), "cooldown")
        self.assertEqual(accept(c, 12, 5), "confirming")
        self.assertEqual(accept(c, 14, 6), "confirming")
        self.assertEqual(accept(c, 16, 6), "extended")

    def test_large_risk_increase_bypasses_shorten_cooldown(self):
        c = Controller(settings(shorten_confirmations=3), initial_interval=4, start_step=0)
        self.assertEqual(accept(c, 1, 4, 1), "same_interval")
        self.assertEqual(accept(c, 2, 2, 2), "risk_increase")
        self.assertEqual(c.plan.next_step, 3)

    def test_bad_solution_leaves_committed_plan_in_force(self):
        c = Controller(settings(), initial_interval=4, start_step=0)
        original = c.plan
        for solution in (Solution("no_feasible_interval"), Solution("insufficient_data"),
                         result(3, J=float("nan")), result(3, feasible=False), result(9)):
            with self.subTest(solution=solution):
                self.assertEqual(c.propose(4, 0.0, solution).plan, original)
        self.assertEqual(c.plan, original)

    def test_resize_proposal_only_applies_after_acknowledgment(self):
        c = Controller(settings(shorten_cooldown_steps=0), initial_interval=4, start_step=0)
        decision = c.propose(2, 0.0, result(2))
        self.assertEqual(c.plan.version, 0)
        c.apply(decision.plan)
        self.assertEqual(c.plan.version, 1)

    def test_restore_uses_only_the_selected_checkpoint(self):
        config = settings(shorten_cooldown_steps=0)
        c = Controller(config, initial_interval=4, start_step=0)
        accept(c, 3, 2)
        saved = c.commit(c.trigger(4), decided_ns=123, inputs={"cost": 1.2})
        c.trigger(6)
        resumed = Controller(config, initial_interval=4, start_step=4, snapshot=saved)
        self.assertEqual((resumed.plan.version, resumed.plan.next_step, resumed.durable_step), (1, 6, 4))
        self.assertEqual(resumed.pending, set())
        self.assertTrue(resumed.due(6))
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            Controller(config, initial_interval=4, start_step=6, snapshot=saved)

    def test_rejects_duplicate_and_invalid_initial_plan(self):
        c = Controller(settings(), initial_interval=4, start_step=0)
        c.trigger(4)
        with self.assertRaisesRegex(ValueError, "step"):
            c.trigger(4)
        for stride in (0, None, True):
            with self.subTest(stride=stride), self.assertRaises(ValueError):
                Controller(settings(), initial_interval=stride, start_step=0)

    def test_explicit_rates_and_live_risk_expiry(self):
        self.assertEqual(read_risk(settings(), 50_000_000_000).rate, 0)
        with TemporaryDirectory() as root:
            path = Path(root) / "risk.json"
            config = settings(rollback_rate_per_hour=None, risk_file=str(path))
            fields = dict(observed_ns=49_000_000_000, scope="task_rollback", unit="1/hour",
                          rate=0.5, source="independent risk estimate", valid=True)
            path.write_text(json.dumps(fields))
            self.assertEqual(read_risk(config, 50_000_000_000).source, fields["source"])
            with self.assertRaisesRegex(ValueError, "stale"):
                read_risk(config, 60_000_000_000)
            path.write_text(json.dumps(fields | {"scope": "task_event"}))
            with self.assertRaisesRegex(ValueError, "task_rollback"):
                read_risk(config, 50_000_000_000)
            path.write_text("[]")
            with self.assertRaisesRegex(ValueError, "JSON object"):
                read_risk(config, 50_000_000_000)

    def test_measured_input_pipeline_with_different_rank_and_node_layouts(self):
        for placement, scale, buffer, budget, rate in (
            (("n0",), 0.5, 10, 20, 0),
            (("n0", "n0"), 2.0, 1_000, 200, 10),
            (("n0", "n0", "n1", "n1"), 3.0, 10_000, 50_000, 30),
        ):
            with self.subTest(placement=placement, scale=scale, buffer=buffer, rate=rate):
                rows = []
                for rank, host in enumerate(placement):
                    for source in captured_events():
                        row = source | {"rank": rank, "host": host, "world": len(placement)}
                        for clock in row.keys() & {"at", "start", "end", "wall_ns"}:
                            row[clock] = int(scale * row[clock])
                        if row["event"] == "memory":
                            allocation = {f"shm:{host}:{rank}": buffer}
                            row.update(shm=allocation, request_buffers=allocation, inflight=allocation,
                                       budget_bytes=budget)
                        rows.append(row)
                config = settings(rollback_rate_per_hour=rate)
                bridge = BridgeControl(config, Path("."))
                bridge.controller = Controller(config, initial_interval=2, start_step=3)
                bridge.reader = SimpleNamespace(read=lambda: rows)
                now = max(row["wall_ns"] for row in rows)
                decision, inputs = bridge._evaluate(4, now)
                self.assertEqual(inputs["cost_status"], "ok")
                self.assertEqual(inputs["profiler"]["tau"]["value"], scale)
                self.assertEqual(set(inputs["nodes"]), set(placement))
                self.assertEqual(inputs["unprotected_steps"], 1)
                self.assertTrue(config.f_min <= (decision.candidate_interval or decision.plan.interval) <= config.f_max)
                old = now + int(21 * 1e9)
                self.assertEqual(bridge._evaluate(4, old)[0].reason, "stale_tau")

    def test_native_save_gate_keeps_fixed_config_and_deduplicates_end(self):
        config = settings()
        policy = Controller(config, initial_interval=4, start_step=0)
        saved, started, boundaries = [], [], []
        bridge = SimpleNamespace(controller=policy, start=started.append, boundary=boundaries.append,
                                 trigger=policy.trigger)
        state = SimpleNamespace(train_state=SimpleNamespace(step=0),
                                cfg=SimpleNamespace(checkpoint=SimpleNamespace(save_interval=4),
                                                    train=SimpleNamespace(train_iters=7)))
        training = SimpleNamespace()

        def native_save(state):
            saved.append(state.train_state.step)

        def native_decide(state):
            divisor = state.cfg.checkpoint.save_interval
            if divisor and state.train_state.step % divisor == 0:
                training.save_checkpoint_and_time(state)

        def native_train(global_state):
            for step in range(1, 8):
                global_state.train_state.step = step
                training.checkpoint_and_decide_exit(global_state)
                self.assertEqual(global_state.cfg.checkpoint.save_interval, 4)
            training.save_checkpoint_and_time(global_state)

        training.train = native_train
        training.checkpoint_and_decide_exit = native_decide
        training.save_checkpoint_and_time = native_save
        pretrain = SimpleNamespace(train=native_train)
        module = "exaft_megatron_patch.recovery_strategies.Dynamic_Checkpoint.controller"
        with patch(module + ".import_module", side_effect=[training, pretrain]):
            with bridge_hooks(bridge):
                pretrain.train(state)
        self.assertEqual(saved, [4, 7])
        self.assertEqual(started, [state])
        self.assertEqual(boundaries, list(range(1, 8)))
        self.assertIs(pretrain.train, native_train)
        self.assertIs(training.save_checkpoint_and_time, native_save)

    def test_checkpoint_visibility_retries_open_after_negative_lookup(self):
        with TemporaryDirectory() as root:
            directory = Path(root)
            for name in (".metadata", "metadata.json", "train_state.pt", PLAN_FILE):
                (directory / name).write_text("committed")
            original = Path.open
            errors = iter([True, False])

            def open_file(path, *args, **kwargs):
                if path.name == ".metadata" and next(errors):
                    raise FileNotFoundError(path)
                return original(path, *args, **kwargs)

            with patch.object(Path, "open", open_file):
                wait_for_checkpoint_files(directory, dynamic=True, timeout=1)

    def test_checkpoint_visibility_requires_plan_only_for_dynamic_run(self):
        with TemporaryDirectory() as root:
            directory = Path(root)
            for name in (".metadata", "metadata.json", "train_state.pt"):
                (directory / name).write_text("committed")
            wait_for_checkpoint_files(directory, dynamic=False, timeout=0)
            with self.assertRaisesRegex(RuntimeError, "unreadable on"):
                wait_for_checkpoint_files(directory, dynamic=True, timeout=0)

    def test_checkpoint_accepts_legacy_plan_and_prefers_current_name(self):
        with TemporaryDirectory() as root:
            directory = Path(root)
            for name in (".metadata", "metadata.json", "train_state.pt"):
                (directory / name).write_text("committed")
            (directory / "ftccl_save_plan.json").write_text('{"checkpoint_step": 4}')
            wait_for_checkpoint_files(directory, dynamic=True, timeout=0)
            self.assertEqual(read_checkpoint_plan(directory), {"checkpoint_step": 4})
            (directory / PLAN_FILE).write_text('{"checkpoint_step": 8}')
            self.assertEqual(read_checkpoint_plan(directory), {"checkpoint_step": 8})

    def test_profile_cursor_bounds_history_and_keeps_partial_lines(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            window = ProfileWindow(root, "test", 1, window_steps=3)
            path = Path(directory) / (window.prefix + "r0.123.trainer.jsonl")

            def row(kind, step, **fields):
                return json.dumps(dict(event=kind, rank=0, run="test", generation=1,
                                       wall_ns=step, step=step, **fields)) + "\n"

            with path.open("w") as out:
                for i in range(1, 31):
                    out.write(row("step", i, start=i, end=i+1))
                out.write(row("step", 31, start=31, end=32).rstrip("\n"))
            self.assertEqual([r["step"] for r in window.read() if r["event"] == "step"], [28, 29, 30])
            with path.open("a") as out:
                out.write("\n")
                out.write(row("commit", 20, request="test:1:20:1", durable=True))
            self.assertEqual([r["step"] for r in window.read() if r["event"] == "step"], [29, 30, 31])
            self.assertEqual([r["step"] for r in window.read() if r["event"] == "commit"], [20])


if __name__ == "__main__":
    unittest.main()
