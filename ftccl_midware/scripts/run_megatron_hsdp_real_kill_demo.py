#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import shutil
import signal
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CanonicalPlan:
    generation: int
    current_failed_ranks: tuple[int, ...]
    physical_failed_ranks: tuple[int, ...]
    survivors: tuple[int, ...]


@dataclass(frozen=True)
class RecoveryArmed:
    generation: int
    iteration_durations: tuple[float, ...]
    topology_hash: str


def read_canonical_plan(request: dict, expected_generation: int) -> CanonicalPlan:
    generation = int(request.get("generation", 0))
    if generation != expected_generation:
        raise ValueError(
            f"expected generation {expected_generation}, got {generation}"
        )
    current = tuple(int(rank) for rank in request.get("failed_ranks", ()))
    physical = tuple(int(rank) for rank in request.get("physical_failed_ranks", ()))
    survivors = tuple(int(rank) for rank in request.get("survivors", ()))
    if not current or len(current) != len(physical):
        raise ValueError(
            "middleware plan must contain matching failed_ranks and "
            "physical_failed_ranks"
        )
    if set(current) & set(survivors):
        raise ValueError("middleware plan overlaps failed ranks and survivors")
    return CanonicalPlan(generation, current, physical, survivors)


def read_recovery_armed(data: dict, plan: CanonicalPlan) -> RecoveryArmed:
    generation = int(data.get("generation", 0))
    if generation != plan.generation:
        raise ValueError(
            f"recovery_armed generation {generation} does not match plan {plan.generation}"
        )
    failed = tuple(int(rank) for rank in data.get("failed_ranks", ()))
    physical = tuple(int(rank) for rank in data.get("physical_failed_ranks", ()))
    if failed != plan.current_failed_ranks:
        raise ValueError("recovery_armed failed ranks do not match canonical plan")
    if physical != plan.physical_failed_ranks:
        raise ValueError(
            "recovery_armed physical failed ranks do not match canonical plan"
        )
    durations = tuple(float(value) for value in data.get("iteration_durations", ()))
    if len(durations) != 3 or any(value <= 0 for value in durations):
        raise ValueError("recovery_armed requires three positive iteration durations")
    topology_hash = str(data.get("topology_hash", ""))
    if not topology_hash:
        raise ValueError("recovery_armed is missing topology_hash")
    return RecoveryArmed(generation, durations, topology_hash)


def sample_random_delay(iteration_durations, rng: random.SystemRandom) -> float:
    durations = tuple(float(value) for value in iteration_durations)
    if len(durations) != 3 or any(value <= 0 for value in durations):
        raise ValueError("random delay requires three positive iteration durations")
    return rng.uniform(0.0, 2.0 * statistics.median(durations))


def parse_csv(value: str | None, count: int, cast):
    if count == 0:
        return ()
    values = [cast(item.strip()) for item in (value or "").split(",") if item.strip()]
    if len(values) == 1:
        values *= count
    if len(values) != count:
        raise ValueError(f"expected one value or {count} values, got {len(values)}")
    return tuple(values)


def build_training_command(args, megatron_home: Path) -> list[str]:
    command = [
        sys.executable,
        str(megatron_home / "pretrain_gpt.py"),
        "--num-layers", str(args.num_layers),
        "--hidden-size", str(args.hidden_size),
        "--ffn-hidden-size", str(args.ffn_hidden_size),
        "--num-attention-heads", str(args.num_attention_heads),
        "--seq-length", str(args.seq_length),
        "--max-position-embeddings", str(args.seq_length),
        "--attention-backend", "auto",
        "--micro-batch-size", "1",
        "--global-batch-size", "8",
        "--train-iters", str(args.train_iters),
        "--weight-decay", "0.1",
        "--adam-beta1", "0.9",
        "--adam-beta2", "0.95",
        "--init-method-std", "0.006",
        "--clip-grad", "1.0",
        "--bf16",
        "--lr", "2.0e-4",
        "--lr-decay-style", "cosine",
        "--min-lr", "2.0e-5",
        "--lr-warmup-fraction", "0.01",
        "--lr-decay-iters", str(args.train_iters),
        "--tensor-model-parallel-size", str(args.tp),
        "--pipeline-model-parallel-size", str(args.pp),
        "--context-parallel-size", str(args.cp),
        "--expert-model-parallel-size", str(args.ep),
        "--cuda-graph-impl", "none",
        "--use-megatron-fsdp",
        "--data-parallel-sharding-strategy", "optim_grads_params",
        "--num-distributed-optimizer-instances",
        str(args.num_distributed_optimizer_instances),
        "--use-distributed-optimizer",
        "--overlap-grad-reduce",
        "--overlap-param-gather",
        "--no-gradient-accumulation-fusion",
        "--calculate-per-token-loss",
        "--init-model-with-meta-device",
        "--ckpt-format", "fsdp_dtensor",
        "--mock-data",
        "--tokenizer-type", "NullTokenizer",
        "--vocab-size", str(args.vocab_size),
        "--data-cache-path", str(Path(args.log_dir) / "cache"),
        "--split", "99,1,0",
        "--no-create-attention-mask-in-dataloader",
        "--no-mmap-bin-files",
        "--num-workers", "1",
        "--log-interval", "1",
        "--eval-interval", "1000",
        "--eval-iters", "0",
        "--tensorboard-dir", str(Path(args.log_dir) / "tb"),
    ]
    if args.ep > 1:
        if args.num_experts <= 0:
            raise ValueError("--num-experts must be positive when --ep > 1")
        command.extend(
            [
                "--num-experts", str(args.num_experts),
                "--moe-router-load-balancing-type", "aux_loss",
                "--moe-aux-loss-coeff", "0.01",
                "--swiglu",
                "--disable-bias-linear",
            ]
        )
    if args.sequence_parallel:
        if args.tp <= 1:
            raise ValueError("--sequence-parallel requires --tp > 1")
        command.append("--sequence-parallel")
    if args.use_tp_pp_dp_mapping:
        command.append("--use-tp-pp-dp-mapping")
    if args.untie_embeddings_and_output_weights:
        command.append("--untie-embeddings-and-output-weights")
    return command


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Megatron with HSDP logical-replica real SIGKILL recovery."
    )
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--ffn-hidden-size", type=int, default=512)
    parser.add_argument("--num-attention-heads", type=int, default=4)
    parser.add_argument("--seq-length", type=int, default=64)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--train-iters", type=int, default=100)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--pp", type=int, default=1)
    parser.add_argument("--cp", type=int, default=1)
    parser.add_argument("--ep", type=int, default=1)
    parser.add_argument("--num-experts", type=int, default=0)
    parser.add_argument("--num-distributed-optimizer-instances", type=int, default=4)
    parser.add_argument("--sequence-parallel", action="store_true")
    parser.add_argument("--use-tp-pp-dp-mapping", action="store_true")
    parser.add_argument("--untie-embeddings-and-output-weights", action="store_true")
    parser.add_argument("--failure-events", type=int, default=1)
    parser.add_argument("--failure-replica", default="random")
    parser.add_argument("--failure-delays")
    parser.add_argument("--replica-closure-mode", choices=("strict", "expand"))
    parser.add_argument("--no-kill", action="store_true")
    parser.add_argument("--master-addr", default="127.0.0.1")
    parser.add_argument("--master-port", type=int, default=30620)
    parser.add_argument("--timeout-seconds", type=int, default=900)
    parser.add_argument("--sync-dir", default="/tmp/ftccl_hsdp_megatron")
    parser.add_argument("--log-dir", default="/tmp/ftccl_hsdp_megatron_logs")
    return parser.parse_args()


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text)
    tmp.replace(path)


def wait_for_marker(path: Path, procs, timeout_seconds: int) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if path.exists():
            return
        failed = {rank: proc.poll() for rank, proc in procs.items() if proc.poll() is not None}
        if failed:
            raise RuntimeError(f"training exited before {path}: {failed}")
        time.sleep(0.1)
    raise TimeoutError(f"timeout waiting for {path}")


def active_processes(procs, killed_ranks):
    return {rank: proc for rank, proc in procs.items() if rank not in killed_ranks}


def kill_replica_and_publish(
    plan: CanonicalPlan,
    procs,
    sync_dir: Path,
    *,
    timeout_seconds: int,
) -> float:
    victims = {rank: procs[rank] for rank in plan.physical_failed_ranks}
    exited = {
        rank: proc.poll()
        for rank, proc in victims.items()
        if proc.poll() is not None
    }
    if exited:
        raise RuntimeError(f"victims exited before requested SIGKILL: {exited}")

    kill_started_at = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(victims)) as executor:
        futures = [
            executor.submit(os.killpg, os.getpgid(proc.pid), signal.SIGKILL)
            for proc in victims.values()
        ]
        for future in concurrent.futures.as_completed(futures):
            future.result()

    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if all(proc.poll() == -signal.SIGKILL for proc in victims.values()):
            break
        time.sleep(0.01)
    else:
        status = {rank: proc.poll() for rank, proc in victims.items()}
        raise TimeoutError(f"victims did not exit after SIGKILL: {status}")

    for current_rank in plan.current_failed_ranks:
        write_atomic(sync_dir / f"killed.{current_rank}", f"{current_rank}\n")
    write_atomic(sync_dir / "trigger", "1\n")
    return kill_started_at


def clear_event_files(sync_dir: Path) -> None:
    for name in ("bypass_request.json", "failed_rank", "failed_ranks", "survivors", "trigger"):
        (sync_dir / name).unlink(missing_ok=True)
    for path in sync_dir.glob("killed.*"):
        path.unlink(missing_ok=True)


def prepend_path(value: str, existing: str | None) -> str:
    return value if not existing else f"{value}:{existing}"


def main() -> int:
    args = parse_args()
    if args.failure_events < 1 and not args.no_kill:
        raise ValueError("--failure-events must be positive")
    if args.replica_closure_mode and args.ep <= 1:
        raise ValueError("--replica-closure-mode is only valid when --ep > 1")

    event_count = 0 if args.no_kill else args.failure_events
    replicas = parse_csv(args.failure_replica, event_count, str)
    delays = (
        parse_csv(args.failure_delays, event_count, float)
        if args.failure_delays
        else None
    )
    rng = random.SystemRandom()
    midware_dir = Path(__file__).resolve().parents[1]
    project_root = midware_dir.parent
    megatron_home = Path(os.environ.get("MEGATRON_HOME", "/workspace/Megatron-LM"))
    fccl_library = Path(
        os.environ.get(
            "FTCCL_FCCL_LIBRARY",
            str(project_root / "ftccl_lib" / "build" / "lib" / "libnccl.so.2"),
        )
    )
    middleware_library = midware_dir / "build" / "libftccl_midware.so"
    for required in (megatron_home / "pretrain_gpt.py", fccl_library, middleware_library):
        if not required.exists():
            raise FileNotFoundError(required)

    sync_dir = Path(args.sync_dir)
    log_dir = Path(args.log_dir)
    shutil.rmtree(sync_dir, ignore_errors=True)
    shutil.rmtree(log_dir, ignore_errors=True)
    sync_dir.mkdir(parents=True)
    (log_dir / "cache").mkdir(parents=True)
    (log_dir / "tb").mkdir(parents=True)

    command = build_training_command(args, megatron_home)
    base_env = os.environ.copy()
    base_env.update(
        {
            "MASTER_ADDR": args.master_addr,
            "MASTER_PORT": str(args.master_port),
            "WORLD_SIZE": str(args.world_size),
            "FTCCL_RECOVERY_MODE": "hsdp",
            "FTCCL_PATCH_ENABLE": "1",
            "FTCCL_BYPASS_ENABLE": "1",
            "FTCCL_BYPASS_DIR": str(sync_dir),
            "FTCCL_BYPASS_WORLD_SIZE": str(args.world_size),
            "FTCCL_BYPASS_TRIGGER_AT_START": "0",
            "FTCCL_BYPASS_VICTIM_MODE": "noop",
            "FTCCL_DETECT_ENABLE": "0",
            "FTCCL_DETECT_CCLD_ENABLE": "0",
            "FTCCL_HSDP_CONTROL_PORT": str(args.master_port + 1),
            "FTCCL_FCCL_LIBRARY": str(fccl_library),
            "NCCL_ALGO": "RING",
            "NCCL_PROTO": "SIMPLE",
            "NCCL_DEBUG": os.environ.get("NCCL_DEBUG", "WARN"),
            "PYTHONUNBUFFERED": "1",
        }
    )
    base_env["LD_PRELOAD"] = prepend_path(
        str(middleware_library), base_env.get("LD_PRELOAD")
    )
    base_env["LD_LIBRARY_PATH"] = prepend_path(
        str(fccl_library.parent), base_env.get("LD_LIBRARY_PATH")
    )
    base_env["PYTHONPATH"] = prepend_path(
        str(midware_dir / "python"),
        prepend_path(str(megatron_home), base_env.get("PYTHONPATH")),
    )
    base_env.pop("CUDA_DEVICE_MAX_CONNECTIONS", None)

    procs: dict[int, subprocess.Popen] = {}
    logs = {}
    killed_original_ranks: set[int] = set()
    ctl_script = midware_dir / "scripts" / "ftccl_bypassctl.py"
    try:
        for rank in range(args.world_size):
            env = base_env.copy()
            env.update({"RANK": str(rank), "LOCAL_RANK": str(rank), "NODE_RANK": "0"})
            handle = (log_dir / f"rank{rank}.log").open("wb")
            logs[rank] = handle
            procs[rank] = subprocess.Popen(
                command,
                cwd=megatron_home,
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                preexec_fn=os.setsid,
            )
        print(
            f"[hsdp-supervisor] launched world={args.world_size} command={' '.join(command)}",
            flush=True,
        )

        current_world_size = args.world_size
        for event_index in range(event_count):
            generation = event_index + 1
            clear_event_files(sync_dir)
            ctl_command = [
                sys.executable,
                str(ctl_script),
                "--sync-dir", str(sync_dir),
                "request",
                "--replica", replicas[event_index],
                "--world-size", str(current_world_size),
                "--generation", str(generation),
                "--source", "supervisor",
                "--reason", "hsdp-real-sigkill",
            ]
            if args.replica_closure_mode:
                ctl_command.extend(["--closure-mode", args.replica_closure_mode])
            subprocess.run(ctl_command, check=True)
            if event_index == 0:
                wait_for_marker(
                    sync_dir / "middleware_ready", procs, args.timeout_seconds
                )
            armed_path = sync_dir / f"recovery_armed.{generation}"
            wait_for_marker(
                armed_path,
                active_processes(procs, killed_original_ranks),
                args.timeout_seconds,
            )
            request = json.loads((sync_dir / "bypass_request.json").read_text())
            plan = read_canonical_plan(request, generation)
            armed_text = armed_path.read_text()
            armed = read_recovery_armed(json.loads(armed_text), plan)
            delay = (
                delays[event_index]
                if delays
                else sample_random_delay(armed.iteration_durations, rng)
            )
            print(
                f"[hsdp-supervisor] generation={generation} armed "
                f"topology_hash={armed.topology_hash} "
                f"iteration_durations={list(armed.iteration_durations)} "
                f"sampled_delay={delay:.6f}s "
                f"current_failed={list(plan.current_failed_ranks)} "
                f"physical_failed={list(plan.physical_failed_ranks)}",
                flush=True,
            )
            time.sleep(delay)
            if armed_path.read_text() != armed_text:
                raise RuntimeError("recovery_armed changed before SIGKILL")
            kill_started_at = kill_replica_and_publish(
                plan,
                procs,
                sync_dir,
                timeout_seconds=args.timeout_seconds,
            )
            recovery_started_at = time.monotonic()
            killed_original_ranks.update(plan.physical_failed_ranks)
            print(
                f"[hsdp-supervisor] generation={generation} kill_monotonic="
                f"{kill_started_at:.6f} trigger_after_victims_exit=1",
                flush=True,
            )
            wait_for_marker(
                sync_dir / f"recovery_ready.{generation}",
                active_processes(procs, killed_original_ranks),
                args.timeout_seconds,
            )
            recovery_latency = time.monotonic() - recovery_started_at
            print(
                f"[hsdp-supervisor] generation={generation} "
                f"recovery_latency={recovery_latency:.6f}s",
                flush=True,
            )
            current_world_size = len(plan.survivors)

        deadline = time.monotonic() + args.timeout_seconds
        survivors = [rank for rank in procs if rank not in killed_original_ranks]
        while time.monotonic() < deadline:
            if all(procs[rank].poll() is not None for rank in survivors):
                break
            time.sleep(0.5)
        else:
            raise TimeoutError("timeout waiting for survivor training completion")

        exit_codes = {rank: proc.wait() for rank, proc in procs.items()}
        bad_survivors = {
            rank: exit_codes[rank] for rank in survivors if exit_codes[rank] != 0
        }
        bad_victims = {
            rank: exit_codes[rank]
            for rank in killed_original_ranks
            if exit_codes[rank] != -signal.SIGKILL
        }
        if bad_survivors or bad_victims:
            raise RuntimeError(
                f"unexpected exit codes survivors={bad_survivors} victims={bad_victims}; "
                f"logs={log_dir}"
            )
        print(
            f"FTCCL_HSDP_REAL_KILL_PASS events={event_count} "
            f"killed={sorted(killed_original_ranks)} exit_codes={exit_codes} logs={log_dir}",
            flush=True,
        )
        return 0
    finally:
        for handle in logs.values():
            handle.close()
        for proc in procs.values():
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass


if __name__ == "__main__":
    sys.exit(main())
