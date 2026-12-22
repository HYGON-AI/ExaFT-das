# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Warm Standby control-plane tests. No accelerator or Megatron import required."""

from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "python"))
from ftccl_megatron_patch.recovery_execution import execute_worker_operations
from ftccl_megatron_patch.recovery_strategy import RecoveryContext, RecoveryPlan, StrategyRegistry
from ftccl_megatron_patch.recovery_strategies import Warm_Standby
from ftccl_megatron_patch.recovery_strategies.Warm_Standby import protocol, rejoin, runtime, worker
from ftccl_megatron_patch.recovery_strategies.Warm_Standby.strategy import Fault


class StandbyTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.slot = dict(job="j", host="spare", rank=1, device=0, token="unique", generation=1)

    def resident(self):
        resident = protocol.Resident(self.root, self.slot)
        for state in ("PROVISIONING", "ENV_READY", "HEALTH_CHECK", "READY"):
            resident.transition(state)
        return resident

    def test_default_and_legacy_plan(self):
        plan = RecoveryPlan("checkpoint", launch_ranks=(0, 1))
        self.assertNotIn("activate_ranks", plan.to_dict())
        self.assertNotIn("rejoin_ranks", plan.to_dict())
        self.assertEqual(RecoveryPlan.from_dict(plan.to_dict()), plan)
        env = dict(os.environ, FTCCL_ROOT=str(self.root))
        env.pop("FTCCL_HSDP_RECOVERY_STRATEGY", None)
        (self.root / "env.sh").write_text("exit 37\n")
        self.assertEqual(subprocess.run(["bash", BASE / "scripts/run_megatron_hsdp_multinode.sh"],
                                        env=env).returncode, 37)
        self.assertFalse((self.root / "status.json").exists())

    def test_explicit_switch_required(self):
        result = subprocess.run([sys.executable, BASE / "scripts/run_megatron_bridge_warm_standby.py"],
                                capture_output=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn(b"--recovery-strategy", result.stderr)

    def context(self, prewarm=True):
        return RecoveryContext(48, 24, "samples", job="j", workers=[("a", 0), ("b", 0)],
                               spares={1: ("spare", 0)}, ready={1: self.slot}, prewarm=prewarm,
                               fault=Fault("j", 0, 1, "b", 0, 120, -9),
                               source=dict(job="j", generation=0, world=2, step=2, samples=16))

    def test_plan_dispatch(self):
        registry = StrategyRegistry()
        registry.register_strategy("Warm_Standby", Warm_Standby.WarmStandby())
        for warm in (True, False):
            plan = registry["Warm_Standby"].build_plan(self.context(warm))
            self.assertEqual(RecoveryPlan.from_dict(plan.to_dict()), plan)
            launches, activations, kept = [], [], []
            execute_worker_operations(plan, launch=launches.append, activate=activations.append,
                                      rejoin=kept.append)
            self.assertEqual(activations, [1] if warm else [])
            self.assertEqual(launches, [] if warm else [1])
            self.assertEqual(kept, [0])
            self.assertEqual(plan.restart_ranks, ())
            self.assertEqual(plan.source_iteration, 2)
            with self.assertRaises(ValueError):
                execute_worker_operations(replace(plan, launch_ranks=(0, 1), activate_ranks=(1,)),
                                          launch=self.fail, activate=self.fail)

    def test_only_rank_eleven_moves_and_other_spares_do_not_collide(self):
        for warm in (False, True):
            ctx = RecoveryContext(
                9, 8, "samples", job="j", workers=[(h, d) for h in ("a", "b") for d in range(8)],
                spares={r: ("c", r - 8) for r in range(8, 16)}, ready={11: self.slot}, prewarm=warm,
                fault=Fault("j", 0, 11, "b", 3, 120, -9),
                source=dict(job="j", generation=0, world=16, step=8, samples=512))
            plan = Warm_Standby.WarmStandby().build_plan(ctx)
            self.assertEqual(plan.launch_ranks, () if warm else (11,))
            self.assertEqual(plan.activate_ranks, (11,) if warm else ())
            self.assertEqual(plan.rejoin_ranks, tuple(r for r in range(16) if r != 11))
            self.assertFalse(plan.restart_ranks)
        standby = self.root / "g1-r8"
        standby.mkdir()
        owned = runtime.Worker.__new__(runtime.Worker)
        owned.directory = self.root / "g0-r8"
        owned.slot = dict(self.slot, host="b", rank=8, generation=0)
        owned.current = dict(state="ACTIVE", worker=dict(slot=owned.slot, pid=37))
        owned.command = {}
        owned.log = self.root / "supervisor.jsonl"
        with patch.object(owned, "exit_status", return_value=None):
            owned.rejoin(1, "a", 2)
            with self.assertRaises(RuntimeError):
                owned.rejoin(1, "a", 2)
        self.assertTrue((self.root / "rejoin1-r8").is_dir())
        self.assertEqual(list(standby.iterdir()), [])

    def test_rejoin_requires_current_survivor(self):
        plan = Warm_Standby.WarmStandby().build_plan(self.context())
        identity = dict(slot=dict(self.slot, rank=0, generation=0), pid=35)
        ticket = dict(worker=identity, generation=1, expires_ns=time.time_ns() + 5_000_000_000)
        rejoin.validate_rejoin(ticket, identity, plan.to_dict())
        for change in (dict(generation=0), dict(expires_ns=0), dict(worker=dict(identity, pid=22))):
            with self.assertRaises(ValueError):
                rejoin.validate_rejoin(dict(ticket, **change), identity, plan.to_dict())
        with self.assertRaises(ValueError):
            execute_worker_operations(plan, launch=self.fail, activate=self.fail)
        with self.assertRaises(ValueError):
            execute_worker_operations(replace(plan, rejoin_ranks=(1,), activate_ranks=(0,)),
                                      launch=self.fail, activate=self.fail, rejoin=self.fail)

    def test_spare_and_primaries_prepare_together_and_release_only_after_ready(self):
        events = []
        args = SimpleNamespace(job_id="j", cold_start=False, workers=[("a", 0), ("b", 0)], spares={1: ("s", 0)},
                               run_dir=self.root, ready_timeout=2, activation_timeout=2)
        supervisor = runtime.Supervisor(args, None)

        class Stub:
            def __init__(self, args, slot, **kwargs):
                events.append(("launch", slot["host"]))
                self.slot = slot

            def wait(self, state, timeout):
                events.append((state, self.slot["host"]))
                return self.ready()

            def ready(self):
                return dict(slot=self.slot, pid=48)

            def release(self, identity, timeout):
                events.append(("release", self.slot["host"]))
                self.command = {"activate": dict(worker=identity)}

            def cancel(self):
                pass

            def join(self):
                pass

        with patch.object(runtime, "Worker", Stub), patch.object(supervisor, "monitor", return_value=None):
            supervisor.run()
        self.assertEqual([action for action, _ in events[:3]], ["launch"] * 3)
        self.assertEqual([action for action, _ in events[3:6]], ["READY"] * 3)
        self.assertEqual(events[6:8], [("release", "a"), ("release", "b")])
        with (patch.object(Stub, "wait", side_effect=TimeoutError), patch.object(Stub, "release") as release,
              self.assertRaises(TimeoutError)):
            supervisor.release_training()
        release.assert_not_called()

    def test_reject_stale_fault_or_commit(self):
        for field in ("generation", "job", "rank", "host", "device", "status"):
            ctx = self.context()
            ctx.candidates["fault"] = replace(ctx.fault, **{field: 0 if field == "status" else 99})
            with self.assertRaises(ValueError):
                Warm_Standby.WarmStandby().build_plan(ctx)
        ctx = self.context()
        ctx.source["generation"] = 1
        with self.assertRaises(ValueError):
            Warm_Standby.WarmStandby().build_plan(ctx)

    def test_prepare_or_health_failure(self):
        protocol.publish(self.root / "request.json", dict(slot=self.slot, standby=False, leases=str(self.root)))
        for prepare, error in ((True, "PREPARE_FAILED"), (False, "HEALTH_CHECK_FAILED")):
            with (patch.object(worker, "_initialize", side_effect=OSError if prepare else None),
                  patch.object(worker, "_health", side_effect=OSError), self.assertRaises(OSError)):
                worker.work(self.root)
            self.assertEqual(protocol.read(self.root / "status.json")["state"], error)
            with self.assertRaises(RuntimeError):
                protocol.ready_identity(self.root, self.slot, 10)

    def test_stale_unavailable_and_cancel(self):
        resident = self.resident()
        with patch.object(protocol.time, "time_ns", return_value=time.time_ns() + 20_000_000_000):
            with self.assertRaises(RuntimeError):
                protocol.ready_identity(self.root, self.slot, 10)
        (self.root / "cancel").touch()
        self.assertFalse(resident.wait_for_activation(self.fail, 1, 10))
        self.assertEqual(resident.state, "CANCELLED")
        with self.assertRaises(RuntimeError):
            resident.transition("READY")
        self.resident().transition("NODE_UNAVAILABLE")
        with self.assertRaises(RuntimeError):
            protocol.ready_identity(self.root, self.slot, 10)

    def test_reject_misrouted_commands(self):
        resident = self.resident()
        for field in self.slot:
            wrong = dict(slot={**self.slot, field: "wrong"}, pid=os.getpid())
            protocol.publish(self.root / "activate.json", dict(worker=wrong))
            with self.assertRaises(ValueError):
                resident.wait_for_activation(self.fail, 1, 10)
            self.assertEqual(resident.state, "READY")

    def test_expired_activation(self):
        resident = self.resident()
        protocol.publish(self.root / "activate.json", dict(worker=resident.identity, expires_ns=0))
        with self.assertRaises(TimeoutError):
            resident.wait_for_activation(lambda: None, 1, 10)
        self.assertEqual(resident.state, "ACTIVATION_TIMEOUT")

    def test_device_exclusion(self):
        with protocol.device_lease(self.root, "s", 0):
            with self.assertRaises(BlockingIOError), protocol.device_lease(self.root, "s", 0):
                self.fail("double lease")
        with protocol.device_lease(self.root, "s", 0):
            pass

    def test_exit_delivered_before_agent_disconnect(self):
        resident = self.resident()
        node = SimpleNamespace(slot=self.slot, channel=threading.Lock(), command={"cancel": True},
                               exited=None, disconnected=False)
        status = protocol.read(self.root / "status.json")
        event = dict(slot=self.slot, pid=resident.identity["pid"], status=-9)
        with protocol.ControlServer("127.0.0.1") as server:
            server.workers[self.slot["token"]] = node
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with protocol.control_channel(dict(slot=self.slot, control=server.server_address)) as exchange:
                    self.assertTrue(exchange(status)["cancel"])
                    self.assertEqual(node.current, status)
                    exchange(status, event)
                    self.assertEqual(node.exited, event)
            finally:
                server.shutdown()
                thread.join()

    def test_live_process_and_single_activation(self):
        child = subprocess.Popen([sys.executable, __file__, "--resident", str(self.root)])
        try:
            limit = time.monotonic() + 5
            while time.monotonic() < limit:
                if (self.root / "heartbeat").exists():
                    break
                time.sleep(0.02)
            self.assertTrue((self.root / "heartbeat").exists())
            identity = protocol.ready_identity(self.root, self.slot, 5)
            self.assertEqual(identity["pid"], child.pid)
            command = dict(worker=identity, expires_ns=time.time_ns() + 5_000_000_000)
            protocol.publish(self.root / "activate.json", command, once=True)
            with self.assertRaises(FileExistsError):
                protocol.publish(self.root / "activate.json", command, once=True)
            self.assertEqual(child.wait(timeout=5), 0)
            final = protocol.read(self.root / "status.json")
            self.assertEqual(final["worker"], identity)
            self.assertEqual(final["state"], "ACTIVE")
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--resident"]:
        case = StandbyTests()
        case.setUp()
        case.root = Path(sys.argv[2])
        case.resident().wait_for_activation(lambda: (case.root / "heartbeat").touch(), 0.1, 5)
        case.doCleanups()
    else:
        unittest.main()
