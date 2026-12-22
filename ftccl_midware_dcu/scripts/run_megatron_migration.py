#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Fixed-rank migration from a committed snapshot after a worker failure."""
from __future__ import annotations

import argparse
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from ftccl_megatron_patch import migration


def worker(root: Path, rank: int, incarnation: int) -> int:
    config = migration.read_json(root / "launch.json")
    plan = migration.MigrationPlan.from_dict(migration.read_json(root / "plan.json"))
    generation = 0 if incarnation == 0 else plan.generation
    placement = (plan.before if generation == 0 else plan.after)[rank]
    car_mode = config.get("car_profile") is not None
    if placement.incarnation != incarnation and not (car_mode and incarnation == 1):
        raise ValueError("worker incarnation does not match placement")
    env = os.environ.copy()
    repo = Path(config["repo"])
    env.update({
        "RANK": str(rank), "LOCAL_RANK": "0", "WORLD_SIZE": str(plan.world_size),
        "HIP_VISIBLE_DEVICES": str(placement.device),
        "MASTER_ADDR": config["master_addr"], "MASTER_PORT": str(config["master_port"]),
        "FTCCL_MIGRATION_DIR": str(root), "FTCCL_MIGRATION_GENERATION": str(generation),
        "FTCCL_MIGRATION_TIMEOUT": str(config["timeout"]),
        "FTCCL_MIGRATION_FAULT_MODE": "1" if config.get("fault_mode") else "0",
        "FTCCL_PATCH_ENABLE": "1", "FTCCL_RECOVERY_MODE": "hsdp",
        "FTCCL_HSDP_RECOVERY_STRATEGY": "car" if car_mode else "migrate", "FTCCL_HSDP_RECOVERY_WATCHER": "0",
        "FTCCL_BYPASS_ENABLE": "0", "FTCCL_DETECT_ENABLE": "0",
        "FTCCL_DETECT_CCLD_ENABLE": "0", "PYTHONUNBUFFERED": "1",
        "FTCCL_HSDP_SNAPSHOT_DEVICE": "cpu",
        "MEGATRON_SKIP_UNIFIED_MEMORY_BUILD": "1",
        "TORCHDYNAMO_DISABLE": "1",
        "TORCH_NCCL_ASYNC_ERROR_HANDLING": "0", "NCCL_ASYNC_ERROR_HANDLING": "0",
        "PYTHONPATH": os.pathsep.join((str(repo / "ftccl_midware_dcu/python"),
                                      str(repo / "Megatron-LM"), env.get("PYTHONPATH", ""))),
    })
    if car_mode:
        env["FTCCL_ENABLE"] = "1"
    # Both modes use native RCCL abort/reinitialization, not the bypass interposer.
    env.pop("LD_PRELOAD", None)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.pop("ROCR_VISIBLE_DEVICES", None)
    if "--use-megatron-fsdp" in config["training_args"]:
        # env.sh defaults to one connection for TP. HSDP overlaps shard traffic.
        if env.get("CUDA_DEVICE_MAX_CONNECTIONS", "1") == "1":
            env["CUDA_DEVICE_MAX_CONNECTIONS"] = "8"
    command = [config["python"], str(repo / "Megatron-LM/pretrain_gpt.py"), *config["training_args"]]
    if config.get("verify_state"):
        command.insert(1, str(repo / "ftccl_midware_dcu/tests/migration_megatron_observer.py"))
    with (root / f"rank.{rank}.{incarnation}.log").open("xb") as log:
        child = subprocess.Popen(command, cwd=repo, env=env, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        migration.write_json(root / f"worker.{rank}.{incarnation}.json", {
            "rank": rank, "incarnation": incarnation, "pid": child.pid,
            "host": socket.gethostname(), "device": placement.device,
        })
        try:
            while child.poll() is None:
                if (root / "stop.json").exists() or (root / f"kill.{rank}.{incarnation}.json").exists():
                    os.killpg(child.pid, signal.SIGKILL)
                    break
                time.sleep(0.1)
            status = child.wait(timeout=config["timeout"])
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        migration.write_json(root / f"exit.{rank}.{incarnation}.json", {"status": status})
    return 128 - status if status < 0 else status


def probe_resource(root, rank):
    """Run on the reserved spare; verify the actual device, ABI and rendezvous."""
    from datetime import timedelta

    config = migration.read_json(root / "launch.json")
    plan = migration.MigrationPlan.from_dict(migration.read_json(root / "plan.json"))
    os.environ["HIP_VISIBLE_DEVICES"] = str(plan.after[rank].device)
    for key in ("CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        os.environ.pop(key, None)
    import torch
    import torch.distributed as dist
    from ftccl_megatron_patch.car_worker import device_fingerprint

    torch.cuda.set_device(0)
    store = dist.TCPStore(config["master_addr"], config["master_port"], None, False,
                          timedelta(seconds=min(config["timeout"], 30)))
    if store.get("car/run_dir").decode() != str(root):
        raise ValueError("spare joined a different job's rendezvous")
    migration.write_json(root / f"resource.{rank}.json", {
        "fingerprint": device_fingerprint(), "joinable": True,
    })
    return 0


def wait_records(root, names, handles, timeout, allowed_dead=()):
    deadline = time.monotonic() + timeout
    while not all((root / name).exists() for name in names):
        for identity, handle in handles.items():
            if identity not in allowed_dead and handle.poll() is not None:
                raise RuntimeError(f"worker {identity} exited while waiting for {names}: {handle.returncode}")
        if time.monotonic() >= deadline:
            missing = [name for name in names if not (root / name).exists()]
            raise TimeoutError(f"missing migration records: {missing}")
        time.sleep(0.1)


def validate_result(plan, initial, final, restored, progress, complete):
    for rank in range(plan.world_size):
        before, after = initial[rank], final[rank]
        if rank in plan.victims:
            if (before["host"], before["pid"]) == (after["host"], after["pid"]):
                raise ValueError("replacement did not create a new process")
        elif before != after:
            raise ValueError("survivor process identity changed")
        for record in (restored[rank], progress[rank], complete[rank]):
            if record["rank"] != rank or record["pid"] != after["pid"] or record["generation"] != plan.generation:
                raise ValueError("migration acknowledgment has stale worker identity")
        if restored[rank]["iteration"] != plan.iteration or progress[rank]["iteration"] <= plan.iteration:
            raise ValueError("migration did not restore and advance the committed iteration")
        if complete[rank]["iteration"] < progress[rank]["iteration"]:
            raise ValueError("completion precedes restored training progress")


def wait_for_fault(root, plan, handles, timeout):
    """Observe actual worker exits. Injection is deliberately outside this function."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        exited = {}
        for placement in plan.before:
            identity = (placement.rank, placement.incarnation)
            path = root / f"exit.{placement.rank}.{placement.incarnation}.json"
            if path.exists():
                status = migration.read_json(path)["status"]
                if placement.rank not in plan.victims or status == 0:
                    raise RuntimeError(f"unexpected worker exit {identity}: {status}")
                exited[placement.rank] = status
            elif handles[identity].poll() is not None:
                raise RuntimeError(f"worker channel {identity} exited without confirmed process status")
        if set(exited) == set(plan.victims):
            fault = {"generation": plan.generation, "iteration": plan.iteration,
                     "failed_ranks": list(plan.victims), "exit_statuses": exited,
                     "source": "worker-exit", "detected_at_unix": time.time()}
            migration.write_json(root / "fault.json", fault)
            return fault
        time.sleep(0.02)
    raise TimeoutError("no confirmed worker failure before migration timeout")


def run(args) -> None:
    plan = migration.MigrationPlan.from_dict(migration.read_json(Path(args.plan)))
    car_profile = None
    if getattr(args, "car_profile", None):
        from ftccl_megatron_patch.car_profile import CostModel

        car_profile = CostModel(migration.read_json(Path(args.car_profile))).to_dict()
    root = Path(args.run_dir).resolve()
    root.mkdir(parents=True, exist_ok=False)
    root.chmod(0o700)
    repo = Path(__file__).resolve().parents[2]
    training_args = args.training_args
    if training_args[:1] == ["--"]:
        training_args = training_args[1:]
    if not training_args:
        raise ValueError("provide Megatron training arguments after --")
    if any(token.split('=')[0] in {"--rank", "--local-rank", "--world-size", "--dist-url"} for token in training_args):
        raise ValueError("the migration launcher owns rank and rendezvous arguments")
    config = dict(repo=str(repo), python=args.python, training_args=training_args,
                  master_addr=args.master_addr, master_port=args.master_port, timeout=args.timeout,
                  fault_mode=getattr(args, "fault_mode", False),
                  verify_state=getattr(args, "verify_state", False))
    if car_profile is not None:
        config["car_profile"] = car_profile
    migration.write_json(root / "plan.json", plan.to_dict())
    migration.write_json(root / "launch.json", config)
    handles, logs = {}, []

    def launch(placement, probe=False):
        command = [args.python, str(Path(__file__).resolve()), "--worker", str(placement.rank),
                   "--incarnation", str(placement.incarnation), "--run-dir", str(root)]
        if probe:
            command.append("--probe")
        remote = (f"source {shlex.quote(str(repo / 'env.sh'))} && "
                  f"source {shlex.quote(str(repo / 'ftccl_midware_dcu/scripts/megatron_env.sh'))} && ")
        # Match the existing HSDP worker's source-then-restore environment order.
        keys = ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONPATH", "OMP_NUM_THREADS")
        preserved = {key: value for key, value in os.environ.items()
                     if key in keys or key.startswith(("NCCL_", "RCCL_", "FTCCL_", "TORCH_", "HSA_"))}
        if car_profile is not None:
            # env.sh enables the interposer and automatic training hooks. The
            # controller/probe must start Python with those hooks disabled.
            preserved.update(FTCCL_ENABLE="0", FTCCL_PATCH_ENABLE="0", FTCCL_BYPASS_ENABLE="0",
                             FTCCL_DETECT_ENABLE="0", FTCCL_HSDP_RECOVERY_WATCHER="0",
                             LD_PRELOAD="", MEGATRON_SKIP_UNIFIED_MEMORY_BUILD="1")
        remote += "exec env " + " ".join(shlex.quote(f"{k}={v}") for k, v in preserved.items())
        remote += " " + shlex.join(command)
        prefix = "probe" if probe else "launcher"
        log = (root / f"{prefix}.{placement.rank}.{placement.incarnation}.log").open("xb")
        logs.append(log)
        if placement.host in {"localhost", "127.0.0.1", socket.gethostname(), socket.getfqdn()}:
            launch_command = ["bash", "-lc", remote]
        else:
            launch_command = ["ssh", "-o", "BatchMode=yes", placement.host,
                              "bash -lc " + shlex.quote(remote)]
        handle = subprocess.Popen(launch_command, stdout=log, stderr=subprocess.STDOUT)
        if not probe:
            handles[(placement.rank, placement.incarnation)] = handle
        return handle

    def probe_resources():
        for rank in plan.victims:
            handle = launch(plan.after[rank], probe=True)
            try:
                status = handle.wait(timeout=min(args.timeout, 60))
            except subprocess.TimeoutExpired:
                handle.terminate()
                handle.wait(timeout=10)
                status = -signal.SIGTERM
            if status != 0:
                migration.write_json(root / f"resource.{rank}.json", {
                    "joinable": False, "fingerprint": None, "probe_exit_status": status,
                })

    def records(prefix):
        return [migration.read_json(root / f"{prefix}.{rank}.json") for rank in range(plan.world_size)]

    try:
        for placement in plan.before:
            launch(placement)
        if car_profile is not None:
            from ftccl_megatron_patch.car_profile import CostModel
            from ftccl_megatron_patch.car_session import supervise

            result = supervise(root, plan, handles, launch, probe_resources, CostModel(car_profile),
                               args.timeout, no_fault=getattr(args, "no_fault", False))
            print(f"FTCCL_CAR_PASS strategy={result.get('strategy', 'control')} logs={root}")
            return
        wait_records(root, [f"snapshot.{r}.json" for r in range(plan.world_size)], handles, args.timeout)
        initial = [migration.read_json(root / f"worker.{p.rank}.{p.incarnation}.json") for p in plan.before]
        manifest = migration.commit_snapshot(root, plan)
        victims = tuple((rank, plan.before[rank].incarnation) for rank in plan.victims)
        if getattr(args, "no_fault", False):
            wait_records(root, [f"complete.{r}.json" for r in range(plan.world_size)], handles, args.timeout)
            for identity, handle in handles.items():
                if handle.wait(timeout=args.timeout) != 0:
                    raise RuntimeError(f"control worker {identity} failed")
            migration.write_json(root / "result.json", {
                "status": "PASS", "mode": "control", "world_size": plan.world_size,
                "initial": initial, "complete": records("complete"),
            })
            print(f"FTCCL_MIGRATION_CONTROL_PASS world_size={plan.world_size} logs={root}")
            return
        if config["fault_mode"]:
            wait_for_fault(root, plan, handles, args.timeout)
            wait_records(root, [f"interrupted.{r}.json" for r in range(plan.world_size)
                                if r not in plan.victims], handles, args.timeout, victims)
        else:
            for rank, incarnation in victims:
                migration.write_json(root / f"kill.{rank}.{incarnation}.json", {"generation": plan.generation})
            wait_records(root, [f"exit.{rank}.{inc}.json" for rank, inc in victims], handles, args.timeout, victims)
            if any(migration.read_json(root / f"exit.{rank}.{inc}.json")["status"] != -signal.SIGKILL for rank, inc in victims):
                raise RuntimeError("victim did not exit through SIGKILL")
        migration.write_json(root / "activate.json", {"generation": plan.generation, "iteration": plan.iteration})
        for rank in plan.victims:
            launch(plan.after[rank])
        wait_records(root, [f"complete.{r}.json" for r in range(plan.world_size)], handles, args.timeout, victims)
        final = [migration.read_json(root / f"worker.{p.rank}.{p.incarnation}.json") for p in plan.after]
        restored, progress, complete = records("restored"), records("progress"), records("complete")
        validate_result(plan, initial, final, restored, progress, complete)
        for rank, record in enumerate(restored):
            if record["digest"] != manifest["ranks"][rank]["digest"]:
                raise ValueError(f"restored state digest mismatch at rank {rank}")
        for identity, handle in handles.items():
            status = handle.wait(timeout=args.timeout)
            if identity not in victims and status != 0:
                raise RuntimeError(f"worker {identity} exited with {status}")
        migration.write_json(root / "result.json", {
            "status": "PASS", "world_size": plan.world_size,
            "initial": initial, "final": final, "progress": progress,
            "fault_mode": config["fault_mode"],
        })
        print(f"FTCCL_MIGRATION_PASS world_size={plan.world_size} logs={root}")
    finally:
        migration.write_json(root / "stop.json", {})
        for handle in handles.values():
            try:
                handle.wait(timeout=10)
            except subprocess.TimeoutExpired:
                handle.terminate()
        for log in logs:
            log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--master-addr")
    parser.add_argument("--master-port", type=int, default=30620)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--worker", type=int)
    parser.add_argument("--incarnation", type=int, default=0)
    parser.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--car-profile", help="Enable cost-aware recovery using a measured CAR profile JSON.")
    parser.add_argument("--fault-mode", action="store_true",
                        help="Resume training after snapshot and recover on confirmed worker exit.")
    parser.add_argument("--no-fault", action="store_true", help="Matched fault-mode control without injection.")
    parser.add_argument("--verify-state", action="store_true", help="Record full final state and rank-local losses for a matched control.")
    parser.add_argument("training_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.no_fault and not args.fault_mode:
        parser.error("--no-fault requires --fault-mode")
    if args.car_profile and (not args.fault_mode or args.verify_state):
        parser.error("--car-profile requires --fault-mode and cannot use the fixed-rank --verify-state observer")
    if args.probe:
        if args.worker is None:
            parser.error("--probe requires --worker")
        return probe_resource(Path(args.run_dir), args.worker)
    if args.worker is not None:
        return worker(Path(args.run_dir), args.worker, args.incarnation)
    if not args.plan or not args.master_addr:
        parser.error("--plan and --master-addr are required for the supervisor")
    if not 1 <= args.master_port <= 65533:
        parser.error("--master-port must leave room for the replacement rendezvous")
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
