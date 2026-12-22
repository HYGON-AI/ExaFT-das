# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""FTCCL supervisor for a worker-exit event and one replacement generation."""

from dataclasses import asdict
import os
import secrets
import signal
import subprocess
import threading
import time

from ...recovery_execution import execute_worker_operations
from ...recovery_strategy import RecoveryContext, StrategyRegistry
from .protocol import ControlServer, check_identity, checked_ready, publish, read, record
from .strategy import Fault, WarmStandby


class Worker:
    def __init__(self, args, slot, *, standby, master, control):
        self.slot = slot
        self.directory = args.run_dir / f"g{slot['generation']}-r{slot['rank']}"
        self.directory.mkdir()
        self.directory.chmod(0o2770)
        self.started = time.monotonic()
        self.timeout = args.ready_timeout
        self.ttl = args.heartbeat_timeout
        self.log = args.run_dir / "supervisor.jsonl"
        self.current = self.exited = None
        self.command = {}
        self.channel = threading.Lock()
        self.disconnected = False
        control.workers[slot["token"]] = self
        spec = dict(slot=slot, standby=standby, world=len(args.workers),
                    control=control.server_address,
                    leases=str(args.lease_dir), master=master, port=args.master_port + slot["generation"],
                    recipe=args.recipe, args=args.recipe_args, ttl=self.ttl, health_script=args.health_script)
        publish(self.directory / "request.json", spec, once=True)
        record(self.log, "PROVISIONING", slot=slot, standby=standby)
        with (self.directory / "output.log").open("w") as out:
            self.process = subprocess.Popen(
                [args.prepare_script, slot["host"], str(slot["device"]), str(self.directory)],
                stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
                env=dict(os.environ, FTCCL_JOB_ID=slot["job"]),
            )

    def wait(self, expected, timeout, *, generation=None):
        deadline = time.monotonic() + timeout
        while True:
            state = self.current
            if self.process.poll() is not None or self.disconnected or self.exited:
                record(self.log, "PREPARE_FAILED" if expected == "READY" else "NODE_UNAVAILABLE",
                       slot=self.slot)
                raise RuntimeError(f"worker exited waiting for {expected}: {self.directory}")
            if (state and state["state"] == expected
                    and (generation is None or state.get("rejoined") == generation)):
                return state["worker"]
            if time.monotonic() >= deadline:
                reason = "ACTIVATION_TIMEOUT" if expected == "ACTIVE" else "PREPARE_FAILED"
                record(self.log, reason, slot=self.slot)
                raise TimeoutError(f"{expected} timed out: {self.directory}")
            time.sleep(0.05)

    def ready(self):
        if self.process.poll() is not None or self.disconnected or self.exited or self.command:
            raise RuntimeError("standby channel lost")
        return checked_ready(self.current, self.slot, self.ttl)

    def release(self, identity, timeout):
        check_identity(identity, self.ready())
        self.command = {"activate": dict(worker=identity, expires_ns=time.time_ns() + int(timeout * 1e9))}

    def activate(self, identity, timeout):
        self.release(identity, timeout)
        record(self.log, "ACTIVATING", worker=identity)
        check_identity(identity, self.wait("ACTIVE", timeout))
        record(self.log, "ACTIVE", worker=identity)

    def rejoin(self, generation, master, timeout):
        if (self.exit_status() is not None or not self.current or self.current["state"] != "ACTIVE"
                or self.command or generation != self.slot["generation"] + 1):
            raise RuntimeError(f"survivor unavailable: {self.directory}")
        identity = self.current["worker"]
        check_identity(self.slot, identity["slot"])
        directory = self.directory.parent / f"rejoin{generation}-r{self.slot['rank']}"
        directory.mkdir()
        directory.chmod(0o2770)
        request = dict(worker=identity, generation=generation, master=master,
                       expires_ns=time.time_ns() + int(timeout * 1e9))
        record(self.log, "REJOIN", worker=identity, generation=generation)
        self.command = {"rejoin": request}

    def exit_status(self):
        if self.exited:
            event = self.exited
            current = self.current
            if not current or current["state"] != "ACTIVE" or event["pid"] != current["worker"]["pid"]:
                raise RuntimeError(f"unconfirmed worker exit: {self.directory}")
            return event["status"]
        if (self.disconnected or self.process.poll() is not None) and not self.exited:
            record(self.log, "NODE_UNAVAILABLE", slot=self.slot)
            raise RuntimeError(f"worker channel lost: {self.directory}")
        if time.monotonic() - self.started > self.timeout:
            state = self.current
            if not state or state["state"] != "ACTIVE":
                raise TimeoutError(f"worker startup timed out: {self.directory}")
        return None

    def cancel(self):
        if self.process.poll() is None and not self.exited and not self.command.get("cancel"):
            self.command = {"cancel": True}
            record(self.log, "CANCELLED", slot=self.slot)

    def join(self):
        try:
            return self.process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(self.process.pid, signal.SIGTERM)
            return self.process.wait(timeout=15)


class Supervisor:
    def __init__(self, args, control):
        self.args = args
        self.control = control
        self.root = args.run_dir
        self.log = self.root / "supervisor.jsonl"
        self.active = {}
        self.spares = {}
        self.owned = []
        self.registry = StrategyRegistry()
        self.registry.register_strategy(WarmStandby.name, WarmStandby())

    def launch(self, rank, placement, generation, *, standby=False, master=None):
        host, device = placement
        slot = dict(job=self.args.job_id, rank=rank, host=host, device=device,
                    generation=generation, token=secrets.token_hex(16))
        worker = Worker(self.args, slot, standby=standby, master=master or self.args.workers[0][0],
                        control=self.control)
        self.owned.append(worker)
        (self.spares if standby else self.active)[rank] = worker
        return worker

    def monitor(self):
        next_check = 0
        finished = set()
        while len(finished) != len(self.active):
            for rank, worker in self.active.items():
                if rank in finished:
                    continue
                status = worker.exit_status()
                if status is None:
                    continue
                if status:
                    slot = worker.slot
                    generation = worker.current.get("rejoined", slot["generation"])
                    fault = Fault(slot["job"], generation, rank, slot["host"], slot["device"],
                                  worker.current["worker"]["pid"], status)
                    record(self.log, "FAULT", source="worker-exit", **asdict(fault))
                    publish(self.root / f"fault.{fault.generation}.json", asdict(fault), once=True)
                    return fault
                finished.add(rank)
            if time.monotonic() >= next_check:
                for spare in self.spares.values():
                    try:
                        spare.ready()
                    except (OSError, ValueError, RuntimeError):
                        record(self.log, "NODE_UNAVAILABLE", slot=spare.slot)
                        raise
                next_check = time.monotonic() + self.args.heartbeat_timeout / 4
            time.sleep(0.05)
        for worker in self.active.values():
            if worker.join():
                raise RuntimeError(f"failed node launcher: {worker.directory}")
        return None

    def recover(self, fault):
        source = read(self.root / "committed.json")
        identities = {rank: worker.ready() for rank, worker in self.spares.items()}
        context = RecoveryContext(
            0, 0, "samples", job=self.args.job_id, workers=self.args.workers,
            spares=self.args.spares, fault=fault, source=source, ready=identities,
            prewarm=not self.args.cold_start,
        )
        plan = self.registry[self.args.recovery_strategy].build_plan(context)
        publish(self.root / "restore.json", source, once=True)
        publish(self.root / "plan.json", plan.to_dict(), once=True)
        record(self.log, "RECOVERY", plan=plan.to_dict())
        placements = list(self.args.workers)
        placements[fault.rank] = self.args.spares[fault.rank]
        self.active = {rank: self.active[rank] for rank in plan.rejoin_ranks}

        def rejoin(rank):
            self.active[rank].rejoin(plan.generation, placements[0][0], self.args.activation_timeout)

        def activate(rank):
            worker = self.spares.pop(rank)
            worker.activate(identities[rank], self.args.activation_timeout)
            self.active[rank] = worker

        def launch(rank):
            self.launch(rank, placements[rank], plan.generation, master=placements[0][0])

        execute_worker_operations(plan, launch=launch, activate=activate, rejoin=rejoin)
        for spare in self.spares.values():
            spare.cancel()
        self.spares.clear()
        for rank in plan.rejoin_ranks:
            worker = self.active[rank]
            identity = worker.wait("ACTIVE", self.args.activation_timeout, generation=plan.generation)
            check_identity(worker.command["rejoin"]["worker"], identity)
            record(self.log, "REJOINED", worker=identity, generation=plan.generation)

    def run(self):
        try:
            if not self.args.cold_start:
                for rank, placement in self.args.spares.items():
                    master = placement[0] if rank == 0 else self.args.workers[0][0]
                    self.launch(rank, placement, 1, standby=True, master=master)
            for rank, placement in enumerate(self.args.workers):
                self.launch(rank, placement, 0)
            self.release_training()
            fault = self.monitor()
            if fault:
                self.recover(fault)
                if self.monitor():
                    raise RuntimeError("replacement generation failed")
            record(self.log, "COMPLETED")
        finally:
            for worker in self.owned:
                worker.cancel()
            for worker in self.owned:
                worker.join()

    def release_training(self):
        # All launchers are already running. Gate the training loop, not preparation.
        for worker in self.owned:
            worker.wait("READY", self.args.ready_timeout)
        for worker in self.spares.values():
            record(self.log, "READY", worker=worker.ready())
        record(self.log, "TRAIN_RELEASED")
        for worker in self.active.values():
            worker.release(worker.ready(), self.args.activation_timeout)
        for worker in self.active.values():
            identity = worker.wait("ACTIVE", self.args.activation_timeout)
            check_identity(worker.command["activate"]["worker"], identity)
            worker.command = {}


def run(args):
    args.run_dir.mkdir(parents=True, exist_ok=False)
    args.run_dir.chmod(0o2700)
    (args.run_dir / "checkpoints").mkdir()
    (args.run_dir / "checkpoints").chmod(0o2770)
    with ControlServer(args.control_addr) as server:
        listener = threading.Thread(target=server.serve_forever, daemon=True)
        listener.start()
        try:
            Supervisor(args, server).run()
        finally:
            server.shutdown()
