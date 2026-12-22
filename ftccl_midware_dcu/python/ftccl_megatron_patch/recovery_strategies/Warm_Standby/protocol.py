# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""One request directory per worker. Only the owner can enter ACTIVE."""

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import socket
from socketserver import StreamRequestHandler, ThreadingTCPServer
import tempfile
import time


def publish(path, data, *, once=False):
    """Publish a complete record on shared storage, optionally without replacement."""
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as out:
        tmp = Path(out.name)
        try:
            json.dump(data, out, allow_nan=False)
            out.flush()
            os.fchmod(out.fileno(), 0o640)
            if once:
                os.link(tmp, path)
            else:
                os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def read(path):
    return json.loads(path.read_text())


def record(path, event, **fields):
    with path.open("a") as stream:
        stream.write(json.dumps(dict(event=event, ns=time.time_ns(), **fields), allow_nan=False) + "\n")


@contextmanager
def device_lease(directory, host, device):
    """All jobs on a shared allocation use the same per-device lock directory."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{host}.{device}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


TRANSITIONS = {
    "DISABLED": {"PROVISIONING"},
    "PROVISIONING": {"ENV_READY", "PREPARE_FAILED"},
    "ENV_READY": {"HEALTH_CHECK"},
    "HEALTH_CHECK": {"READY", "HEALTH_CHECK_FAILED"},
    "READY": {"ACTIVATING", "HEALTH_CHECK_FAILED"},
    "ACTIVATING": {"ACTIVE", "ACTIVATION_TIMEOUT", "HEALTH_CHECK_FAILED"},
    "ACTIVE": set(),
}


def check_identity(expected, actual):
    if actual != expected or any(type(v) is not type(expected[k]) for k, v in actual.items()):
        raise ValueError("job, rank, host, device, generation or worker identity mismatch")


class ControlHandler(StreamRequestHandler):
    """A node agent has one authenticated-by-ticket connection for its lifetime."""

    def handle(self):
        self.connection.settimeout(10)
        line = self.rfile.readline(8192)
        if not line:  # Health check connection.
            return
        slot = json.loads(line)
        worker = self.server.workers.get(slot.get("token"))
        if worker is None:
            return
        check_identity(worker.slot, slot)
        if not worker.channel.acquire(blocking=False):
            return
        try:
            while line := self.rfile.readline(8192):
                update = json.loads(line)
                if update.get("state"):
                    check_identity(slot, update["state"]["worker"]["slot"])
                    worker.current = update["state"]
                if update.get("exit"):
                    check_identity(slot, update["exit"]["slot"])
                    worker.exited = update["exit"]
                self.wfile.write(json.dumps(worker.command).encode() + b"\n")
                if worker.exited:
                    return
        finally:
            worker.disconnected = True
            worker.channel.release()


class ControlServer(ThreadingTCPServer):
    daemon_threads = True
    request_queue_size = 64

    def __init__(self, host):
        self.workers = {}
        super().__init__((host, 0), ControlHandler)


@contextmanager
def control_channel(spec):
    """Keep Slurm process exit and control notifications ordered despite NFS caches."""
    with socket.create_connection(tuple(spec["control"]), timeout=10) as sock:
        with sock.makefile("rwb") as stream:
            stream.write(json.dumps(spec["slot"]).encode() + b"\n")

            def exchange(state, exited=None):
                stream.write(json.dumps(dict(state=state, exit=exited)).encode() + b"\n")
                stream.flush()
                return json.loads(stream.readline(8192))

            yield exchange


def checked_ready(state, slot, ttl):
    if not state:
        raise RuntimeError("missing worker status")
    check_identity(slot, state["worker"]["slot"])
    age = (time.time_ns() - state["ns"]) / 1e9
    if state["state"] != "READY" or not 0 <= age <= ttl or state["worker"]["pid"] <= 0:
        raise RuntimeError("standby is unavailable or stale")
    return state["worker"]


def ready_identity(directory, slot, ttl):
    if (directory / "cancel").exists() or (directory / "exit.json").exists():
        raise RuntimeError("worker stopped")
    return checked_ready(read(directory / "status.json"), slot, ttl)


class Resident:
    def __init__(self, directory, slot):
        self.directory = directory
        self.identity = {"slot": slot, "pid": os.getpid()}
        self.state = "DISABLED"

    def transition(self, state, **fields):
        allowed = TRANSITIONS.get(self.state, set())
        interrupted = self.state in TRANSITIONS and state in {"NODE_UNAVAILABLE", "CANCELLED"}
        if state not in allowed and not interrupted:
            raise RuntimeError(f"illegal transition {self.state} -> {state}")
        self.state = state
        record(self.directory / "events.jsonl", state, worker=self.identity, **fields)
        self.heartbeat()

    def heartbeat(self):
        publish(self.directory / "status.json", dict(state=self.state, ns=time.time_ns(),
                                                    worker=self.identity))

    def wait_for_activation(self, health, period, ttl):
        command = self.directory / "activate.json"
        next_check = time.monotonic() + period
        while True:
            if (self.directory / "cancel").exists():
                self.transition("CANCELLED")
                return False
            if command.exists():
                request = read(command)
                check_identity(self.identity["slot"], request["worker"]["slot"])
                check_identity(self.identity, request["worker"])
                ready_identity(self.directory, self.identity["slot"], ttl)
                self.transition("ACTIVATING")
                health()
                if (self.directory / "cancel").exists():
                    self.transition("CANCELLED")
                    return False
                if time.time_ns() >= request["expires_ns"]:
                    self.transition("ACTIVATION_TIMEOUT")
                    raise TimeoutError("activation expired")
                self.transition("ACTIVE")
                return True
            if time.monotonic() >= next_check:
                health()
                self.heartbeat()
                next_check = time.monotonic() + period
            time.sleep(0.05)
