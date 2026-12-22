# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Keep the initialized training interpreter and HIP context alive until activation."""

import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time

from .protocol import Resident, control_channel, device_lease, publish, read, record


def supervise_child(directory):
    """Observe the actual training PID, independently of the scheduler's exit code."""
    os.umask(0o007)
    spec = read(directory / "request.json")
    library = Path(os.environ["FTCCL_BRIDGE_MIDWARE_LIBRARY"]).resolve(strict=True)
    env = dict(os.environ, LD_PRELOAD=f"{library} {os.getenv('LD_PRELOAD', '')}".strip(),
               FTCCL_PATCH_ENABLE="0", FTCCL_BYPASS_ENABLE="0", FTCCL_DETECT_ENABLE="0",
               FTCCL_HSDP_RECOVERY_WATCHER="0")
    env.pop("FTCCL_RECOVERY_MODE", None)
    if not spec["slot"]["generation"]:
        # c10d's explicit process-group abort requires the watchdog not to kill the PID.
        env.update(TORCH_NCCL_ASYNC_ERROR_HANDLING="0", TORCH_NCCL_RETHROW_CUDA_ERRORS="0",
                   TORCH_NCCL_DUMP_ON_TIMEOUT="0")
    command = [os.getenv("PYTHON_EXEC", sys.executable), str(Path(sys.argv[0]).resolve()),
               "--recovery-strategy", "Warm_Standby", "--worker-dir", str(directory)]
    status = directory / "status.json"
    with control_channel(spec) as exchange:
        child = subprocess.Popen(command, env=env, start_new_session=True)
        sent = set()
        try:
            while child.poll() is None:
                action = exchange(read(status) if status.exists() else None)
                if action.get("cancel"):
                    (directory / "cancel").touch()
                    return
                for name in ("activate", "rejoin"):
                    if name in action and name not in sent:
                        publish(directory / f"{name}.json", action[name], once=True)
                        sent.add(name)
                try:
                    child.wait(timeout=0.1)
                except subprocess.TimeoutExpired:
                    continue
            event = dict(slot=spec["slot"], pid=child.pid, status=child.returncode)
            publish(directory / "exit.json", event, once=True)
            exchange(read(status) if status.exists() else None, event)
        finally:
            # Only this process group, including the persistent async writer.
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
    if child.returncode:
        raise SystemExit(1)


def _initialize(directory, spec):
    slot = spec["slot"]
    if (socket.gethostname().split(".")[0] != slot["host"]
            or os.environ["FTCCL_JOB_ID"] != slot["job"]
            or int(os.environ["FTCCL_PHYSICAL_DEVICE"]) != slot["device"]):
        raise ValueError("worker running on the wrong job, host or device")
    os.environ.update(RANK=str(slot["rank"]), WORLD_SIZE=str(spec["world"]),
                      LOCAL_RANK="0", LOCAL_WORLD_SIZE="1",
                      MASTER_ADDR=spec["master"], MASTER_PORT=str(spec["port"]),
                      FTCCL_WORKER_DIR=str(directory), FTCCL_GENERATION=str(slot["generation"]))
    import torch
    import megatron.bridge
    import megatron.core
    from megatron.bridge.training import pretrain
    from .bridge import train

    if not torch.version.hip or torch.cuda.device_count() != 1 or not torch.distributed.is_nccl_available():
        raise RuntimeError("expected one visible HCU with HIP and RCCL")
    torch.cuda.set_device(0)
    torch.cuda.init()
    rccl = torch.cuda.nccl.version()
    library = os.path.realpath(os.environ["FTCCL_BRIDGE_MIDWARE_LIBRARY"])
    mapped = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()}
    if library not in mapped or not any("/librccl.so" in path for path in mapped):
        raise RuntimeError("FTCCL middleware or RCCL missing from worker mappings")
    record(directory / "events.jsonl", "RUNTIME", pid=os.getpid(), middleware=library,
           slurm_step=os.getenv("SLURM_STEP_ID"), start_ticks=Path("/proc/self/stat").read_text().split()[21],
           bridge=megatron.bridge.__version__, core=megatron.core.__version__,
           torch=torch.__version__, hip=torch.version.hip, rccl=rccl,
           device=torch.cuda.get_device_name(0), recipe=spec["recipe"])
    return train


def _health(directory, spec, *, joined=False):
    import torch

    if torch.ones(1, device="cuda").item() != 1 or torch.distributed.is_initialized() != joined:
        raise RuntimeError("unexpected device or process group state")
    for path in (Path(spec["recipe"]), directory / "request.json"):
        with path.open("rb") as stream:
            if not stream.read(1):
                raise RuntimeError(f"empty training input {path}")
    with tempfile.TemporaryFile(dir=directory.parent / "checkpoints") as check:
        check.write(b"ftccl")
        check.flush()
        os.fsync(check.fileno())
        check.seek(0)
        if check.read() != b"ftccl":
            raise OSError("checkpoint storage readback failed")
    with socket.create_connection(tuple(spec["control"]), timeout=3):
        pass
    if spec["health_script"]:
        subprocess.run([spec["health_script"], str(directory)], check=True, timeout=spec["ttl"] / 2)


def work(directory):
    spec = read(directory / "request.json")
    slot = spec["slot"]
    resident = Resident(directory, slot)
    resident.transition("PROVISIONING")
    try:
        with device_lease(Path(spec["leases"]), slot["host"], slot["device"]):
            train = _initialize(directory, spec)

            def ready():
                def health():
                    _health(directory, spec, joined=not slot["generation"])

                resident.transition("ENV_READY")
                resident.transition("HEALTH_CHECK")
                health()
                resident.transition("READY")
                if spec["standby"] or not slot["generation"]:
                    if not resident.wait_for_activation(health, spec["ttl"] / 4, spec["ttl"]):
                        raise RuntimeError("worker cancelled before release")
                else:
                    resident.transition("ACTIVATING")
                    resident.transition("ACTIVE")

            if slot["generation"] and not spec["standby"]:
                ready()
                train(directory, spec)
            elif spec["standby"]:
                train(directory, spec, ready)
            else:
                from .rejoin import watch_training

                command = watch_training(resident, spec, train, ready)
                if command:
                    previous = directory
                    slot = dict(slot, generation=command["generation"])
                    directory = previous.parent / f"rejoin{slot['generation']}-r{slot['rank']}"
                    spec = dict(spec, slot=slot, master=command["master"], port=spec["port"] + 1)
                    train = _initialize(directory, spec)
                    record(directory / "events.jsonl", "REJOINED", worker=resident.identity,
                           generation=slot["generation"])
                    publish(previous / "status.json", dict(worker=resident.identity, state="ACTIVE",
                                                          ns=time.time_ns(), rejoined=slot["generation"]))
                    train(directory, spec)
            record(directory / "events.jsonl", "FINISHED", pid=os.getpid())
    except Exception as exc:
        if resident.state == "PROVISIONING":
            resident.transition("PREPARE_FAILED", error=str(exc))
        elif resident.state in ("HEALTH_CHECK", "READY", "ACTIVATING"):
            resident.transition("HEALTH_CHECK_FAILED", error=str(exc))
        raise
