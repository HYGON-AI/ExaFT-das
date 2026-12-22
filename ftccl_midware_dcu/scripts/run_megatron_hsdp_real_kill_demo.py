#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import shlex
import shutil
import signal
import socket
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


def run_host_command(host: str, command: str) -> None:
    argv = ["bash", "-c", command] if host == socket.gethostname() else ["ssh", host, command]
    subprocess.run(argv, check=True)


@dataclass
class RankHandle:
    rank: int
    proc: subprocess.Popen | None = None
    host: str | None = None
    pid: int | None = None
    pgid: int | None = None
    exit_path: Path | None = None

    @staticmethod
    def _normalize_status(status: int) -> int:
        return -(status - 128) if status >= 128 else status

    def poll(self):
        if self.proc is not None:
            return self.proc.poll()
        if self.exit_path is not None and self.exit_path.exists():
            text = self.exit_path.read_text().strip()
            if text:
                return self._normalize_status(int(text))
        return None

    def wait(self):
        if self.proc is not None:
            return self.proc.wait()
        while True:
            status = self.poll()
            if status is not None:
                return status
            time.sleep(0.1)

    def kill_group(self) -> None:
        if self.proc is not None:
            os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
            return
        if not self.host or self.pid is None or self.pgid is None:
            raise RuntimeError(f"rank {self.rank} is missing remote host/pid/pgid")
        remote = (
            f"if kill -0 {self.pid} 2>/dev/null; then "
            f"kill -9 {self.pid}; "
            "else "
            f"echo 'rank {self.rank} target already exited: pid={self.pid} pgid={self.pgid}' >&2; "
            "exit 3; "
            "fi"
        )
        run_host_command(self.host, remote)


def read_canonical_plan(request: dict, expected_generation: int) -> CanonicalPlan:
    generation = int(request.get("generation", 0))
    if generation != expected_generation:
        raise ValueError(f"expected generation {expected_generation}, got {generation}")
    current = tuple(int(rank) for rank in request.get("failed_ranks", ()))
    physical = tuple(int(rank) for rank in request.get("physical_failed_ranks", ()))
    survivors = tuple(int(rank) for rank in request.get("survivors", ()))
    if not current or len(current) != len(physical):
        raise ValueError("middleware plan must contain matching failed_ranks and physical_failed_ranks")
    if set(current) & set(survivors):
        raise ValueError("middleware plan overlaps failed ranks and survivors")
    return CanonicalPlan(generation, current, physical, survivors)


def read_recovery_armed(data: dict, plan: CanonicalPlan) -> RecoveryArmed:
    generation = int(data.get("generation", 0))
    if generation != plan.generation:
        raise ValueError(f"recovery_armed generation {generation} does not match plan {plan.generation}")
    failed = tuple(int(rank) for rank in data.get("failed_ranks", ()))
    physical = tuple(int(rank) for rank in data.get("physical_failed_ranks", ()))
    if failed != plan.current_failed_ranks:
        raise ValueError("recovery_armed failed ranks do not match canonical plan")
    if physical != plan.physical_failed_ranks:
        raise ValueError("recovery_armed physical failed ranks do not match canonical plan")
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


def parse_hostfile(path: str | None) -> tuple[tuple[str, int], ...]:
    if not path:
        return ()
    entries: list[tuple[str, int]] = []
    for raw in Path(path).read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        tokens = line.split()
        slots = None
        for token in tokens[1:]:
            if token.startswith("slots="):
                slots = int(token.split("=", 1)[1])
        if slots is None or slots <= 0:
            raise ValueError(f"invalid hostfile line, expected 'host slots=N': {raw}")
        entries.append((tokens[0], slots))
    if not entries:
        raise ValueError(f"hostfile has no active entries: {path}")
    return tuple(entries)


def hostfile_world_size(entries: tuple[tuple[str, int], ...]) -> int:
    return sum(slots for _, slots in entries)


def hostfile_slots_per_node(entries: tuple[tuple[str, int], ...]) -> int:
    slots = entries[0][1]
    if any(value != slots for _, value in entries):
        raise ValueError("heterogeneous hostfile slots are not supported")
    return slots


def default_global_batch_size(args) -> int:
    model_parallel = args.tp * args.pp * args.cp
    if model_parallel <= 0 or args.world_size % model_parallel:
        raise ValueError(
            f"world size {args.world_size} is not divisible by TP*PP*CP={model_parallel}"
        )
    data_parallel = args.world_size // model_parallel
    minimum = 8
    return ((minimum + data_parallel - 1) // data_parallel) * data_parallel


def build_training_command(args, megatron_home: Path) -> list[str]:
    global_batch_size = args.global_batch_size or default_global_batch_size(args)
    command = [
        sys.executable,
        str(megatron_home / "pretrain_gpt.py"),
        "--num-layers", str(args.num_layers),
        "--hidden-size", str(args.hidden_size),
        "--ffn-hidden-size", str(args.ffn_hidden_size),
        "--num-attention-heads", str(args.num_attention_heads),
        "--seq-length", str(args.seq_length),
        "--max-position-embeddings", str(args.seq_length),
        "--transformer-impl", args.transformer_impl,
        "--attention-backend", os.environ.get("FTCCL_ATTENTION_BACKEND", "auto"),
        "--micro-batch-size", "1",
        "--global-batch-size", str(global_batch_size),
        "--train-iters", str(args.train_iters),
        "--weight-decay", "0.1",
        "--adam-beta1", "0.9",
        "--adam-beta2", "0.95",
        "--init-method-std", "0.006",
        "--clip-grad", "1.0",
        f"--{args.precision}",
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
        "--num-distributed-optimizer-instances", str(args.num_distributed_optimizer_instances),
        "--use-distributed-optimizer",
        "--no-gradient-accumulation-fusion",
        "--calculate-per-token-loss",
        "--ckpt-format", "fsdp_dtensor",
        "--mock-data",
        "--tokenizer-type", "NullTokenizer",
        "--vocab-size", str(args.vocab_size),
        "--data-cache-path", str(Path(args.log_dir) / "cache"),
        "--split", "99,1,0",
        "--no-create-attention-mask-in-dataloader",
        "--no-mmap-bin-files",
        "--num-workers", "0",
        "--log-interval", "1",
        "--save-interval", "4" if args.recovery_strategy == "checkpoint" else "1000",
        "--eval-interval", "1000",
        "--eval-iters", "0",
        "--tensorboard-dir", str(Path(args.log_dir) / "tb"),
    ]
    if args.recovery_strategy == "checkpoint":
        checkpoint_dir = Path(args.log_dir) / "checkpoints"
        command.extend([
            "--save", str(checkpoint_dir),
            "--load", str(checkpoint_dir),
            "--use-checkpoint-opt-param-scheduler",
        ])
    if args.group_query_attention:
        command.append("--group-query-attention")
    if args.num_query_groups:
        command.extend(["--num-query-groups", str(args.num_query_groups)])
    if args.normalization:
        command.extend(["--normalization", args.normalization])
    if args.position_embedding_type:
        command.extend(["--position-embedding-type", args.position_embedding_type])
    if args.use_mcore_models:
        command.append("--use-mcore-models")
    if args.use_flash_attn:
        command.append("--use-flash-attn")
    if args.disable_bias_linear and "--disable-bias-linear" not in command:
        command.append("--disable-bias-linear")
    if args.hidden_dropout is not None:
        command.extend(["--hidden-dropout", str(args.hidden_dropout)])
    if args.swiglu and "--swiglu" not in command:
        command.append("--swiglu")
    if args.attention_dropout is not None:
        command.extend(["--attention-dropout", str(args.attention_dropout)])
    if args.window_size:
        command.append(f"--window-size={args.window_size}")
    if args.cp_comm_type:
        command.extend(["--cp-comm-type", args.cp_comm_type])
    if args.ep > 1:
        if args.num_experts <= 0:
            raise ValueError("--num-experts must be positive when --ep > 1")
        command.extend([
            "--num-experts", str(args.num_experts),
            "--moe-router-load-balancing-type", "aux_loss",
            "--moe-aux-loss-coeff", "0.01",
            "--swiglu",
            "--disable-bias-linear",
        ])
    if args.sequence_parallel:
        if args.tp <= 1:
            raise ValueError("--sequence-parallel requires --tp > 1")
        command.append("--sequence-parallel")
    if args.no_persist_layer_norm:
        command.append("--no-persist-layer-norm")
    if args.use_tp_pp_dp_mapping:
        command.append("--use-tp-pp-dp-mapping")
    if args.untie_embeddings_and_output_weights:
        command.append("--untie-embeddings-and-output-weights")
    if args.transformer_impl == "local":
        command.extend(["--no-masked-softmax-fusion", "--no-bias-gelu-fusion",
                        "--no-bias-dropout-fusion", "--no-rope-fusion", "--no-gradient-reduce-div-fusion"])
    return command


def create_parser(recovery_strategies=("bypass", "rebuild-comm", "checkpoint")):
    parser = argparse.ArgumentParser(description="Run Megatron with HSDP logical-replica real SIGKILL recovery.")
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--hostfile")
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--ffn-hidden-size", type=int, default=512)
    parser.add_argument("--num-attention-heads", type=int, default=4)
    parser.add_argument("--num-query-groups", type=int)
    parser.add_argument("--group-query-attention", action="store_true")
    parser.add_argument("--normalization")
    parser.add_argument("--position-embedding-type")
    parser.add_argument("--seq-length", type=int, default=64)
    parser.add_argument("--attention-dropout", type=float)
    parser.add_argument("--hidden-dropout", type=float)
    parser.add_argument("--use-mcore-models", action="store_true")
    parser.add_argument("--use-flash-attn", action="store_true")
    parser.add_argument("--disable-bias-linear", action="store_true")
    parser.add_argument("--swiglu", action="store_true")
    parser.add_argument("--window-size")
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--transformer-impl", default="transformer_engine")
    parser.add_argument("--precision", choices=("bf16", "fp16"), default=os.environ.get("FTCCL_PRECISION", "bf16"))
    parser.add_argument("--train-iters", type=int, default=100)
    parser.add_argument("--global-batch-size", type=int)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--pp", type=int, default=1)
    parser.add_argument("--cp", type=int, default=1)
    parser.add_argument("--cp-comm-type")
    parser.add_argument("--ep", type=int, default=1)
    parser.add_argument("--num-experts", type=int, default=0)
    parser.add_argument("--num-distributed-optimizer-instances", type=int, default=4)
    parser.add_argument("--sequence-parallel", action="store_true")
    parser.add_argument("--no-persist-layer-norm", action="store_true")
    parser.add_argument("--use-tp-pp-dp-mapping", action="store_true")
    parser.add_argument("--untie-embeddings-and-output-weights", action="store_true")
    parser.add_argument("--failure-events", type=int, default=1)
    parser.add_argument("--failure-replica", default="random")
    parser.add_argument("--failure-delays")
    parser.add_argument("--replica-closure-mode", choices=("strict", "expand"))
    parser.add_argument("--recovery-strategy", choices=recovery_strategies, default=recovery_strategies[0])
    parser.add_argument("--no-kill", action="store_true")
    parser.add_argument("--master-addr", default="127.0.0.1")
    parser.add_argument("--master-port", type=int, default=30620)
    parser.add_argument("--timeout-seconds", type=int, default=900)
    parser.add_argument("--sync-dir", default="/tmp/ftccl_hsdp_megatron")
    parser.add_argument("--log-dir", default="/tmp/ftccl_hsdp_megatron_logs")
    return parser


def parse_args():
    return create_parser().parse_args()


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
        statuses = {rank: proc.poll() for rank, proc in procs.items()}
        failed = {
            rank: status
            for rank, status in statuses.items()
            if status is not None and status != 0
        }
        if failed:
            raise RuntimeError(f"training exited before {path}: {failed}")
        if statuses and all(status == 0 for status in statuses.values()):
            raise RuntimeError(f"training completed before {path}")
        time.sleep(0.1)
    raise TimeoutError(f"timeout waiting for {path}")


def active_processes(procs, killed_ranks):
    return {rank: proc for rank, proc in procs.items() if rank not in killed_ranks}


def completed_ranks(sync_dir: Path) -> set[int]:
    ranks: set[int] = set()
    for path in sync_dir.glob("training_complete.*"):
        try:
            ranks.add(int(path.name.split(".", 1)[1]))
        except (IndexError, ValueError):
            continue
    return ranks


def terminate_completed_survivors(procs, survivors: list[int], completed: set[int]) -> None:
    for rank in survivors:
        if rank not in completed:
            continue
        proc = procs[rank]
        if proc.poll() is None:
            try:
                proc.kill_group()
            except (ProcessLookupError, subprocess.CalledProcessError, RuntimeError):
                pass


def kill_remote_rank_batch(host: str, ranks_and_handles: list[tuple[int, RankHandle]]) -> None:
    commands = ["rc=0"]
    for rank, handle in ranks_and_handles:
        if handle.pid is None:
            raise RuntimeError(f"rank {rank} is missing remote pid")
        commands.append(
            f"if kill -0 {handle.pid} 2>/dev/null; then "
            f"kill -9 {handle.pid}; "
            "else "
            f"echo 'rank {rank} target already exited: pid={handle.pid} pgid={handle.pgid}' >&2; "
            "rc=3; "
            "fi"
        )
    commands.append("exit $rc")
    run_host_command(host, "; ".join(commands))


def kill_replica_and_publish(plan: CanonicalPlan, procs, sync_dir: Path, *, timeout_seconds: int) -> float:
    victims = {rank: procs[rank] for rank in plan.physical_failed_ranks}
    exited = {rank: proc.poll() for rank, proc in victims.items() if proc.poll() is not None}
    if exited:
        raise RuntimeError(f"victims exited before requested SIGKILL: {exited}")

    kill_started_at = time.monotonic()
    kill_errors = {}
    local_victims = []
    remote_victims: dict[str, list[tuple[int, RankHandle]]] = {}
    for rank, proc in victims.items():
        if proc.proc is not None:
            local_victims.append((rank, proc))
        else:
            if not proc.host:
                kill_errors[rank] = "missing remote host"
                continue
            remote_victims.setdefault(proc.host, []).append((rank, proc))
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(victims)) as executor:
        futures = {}
        for rank, proc in local_victims:
            futures[executor.submit(proc.kill_group)] = rank
        for host, ranks_and_handles in remote_victims.items():
            futures[executor.submit(kill_remote_rank_batch, host, ranks_and_handles)] = tuple(
                rank for rank, _ in ranks_and_handles
            )
        for future in concurrent.futures.as_completed(futures):
            ranks = futures[future]
            try:
                future.result()
            except Exception as exc:
                if isinstance(ranks, tuple):
                    for rank in ranks:
                        kill_errors[rank] = str(exc)
                else:
                    kill_errors[ranks] = str(exc)
    if kill_errors:
        details = {
            rank: {
                "error": error,
                "host": victims[rank].host,
                "pid": victims[rank].pid,
                "pgid": victims[rank].pgid,
                "status": victims[rank].poll(),
            }
            for rank, error in kill_errors.items()
        }
        raise RuntimeError(f"failed to SIGKILL requested victim ranks: {details}")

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


def wait_for_remote_rank_handles(sync_dir: Path, world_size: int, launcher_proc: subprocess.Popen, timeout_seconds: int) -> dict[int, RankHandle]:
    deadline = time.monotonic() + timeout_seconds
    handles: dict[int, RankHandle] = {}

    def collect_handles() -> None:
        # Directory scans avoid stale negative dentry cache on multi-node NFS
        # when remote workers create their rank_process files.
        for path in sync_dir.glob("rank_process.*.json"):
            try:
                rank = int(path.name.split(".")[1])
            except (IndexError, ValueError):
                continue
            if rank < 0 or rank >= world_size or rank in handles:
                continue
            data = json.loads(path.read_text())
            handles[rank] = RankHandle(
                rank=rank,
                host=str(data["host"]),
                pid=int(data["pid"]),
                pgid=int(data["pgid"]),
                exit_path=sync_dir / f"rank_exit.{rank}",
            )

    while time.monotonic() < deadline:
        collect_handles()
        if len(handles) == world_size:
            return handles
        if launcher_proc.poll() is not None:
            # Remote workers can flush rank_process files shortly after mpirun exits,
            # and multi-node NFS directory entries can appear late. Give metadata a
            # bounded grace window before treating launch as failed.
            grace_deadline = min(deadline, time.monotonic() + 30.0)
            while time.monotonic() < grace_deadline:
                collect_handles()
                if len(handles) == world_size:
                    return handles
                time.sleep(0.2)
            collect_handles()
            if len(handles) == world_size:
                return handles
            raise RuntimeError(f"mpirun exited before all rank process files were written: got {sorted(handles)} of {world_size}")
        time.sleep(0.1)
    raise TimeoutError(f"timeout waiting for rank process files: got {sorted(handles)} of {world_size}")


def make_worker_script(command: list[str], base_env: dict[str, str], sync_dir: Path, log_dir: Path, project_root: Path) -> Path:
    base_env = base_env.copy()
    backend = base_env.get("FTCCL_BACKEND_LIBRARY") or base_env.get("FTCCL_FCCL_LIBRARY")
    if backend:
        base_env.update(FTCCL_BACKEND_LIBRARY=backend, FTCCL_FCCL_LIBRARY=backend)
    worker = sync_dir / "rank_worker.sh"
    env_file = project_root / "env.sh"
    midware_env = project_root / "ftccl_midware_dcu" / "scripts" / "megatron_env.sh"
    keep = [
        "FTCCL_ENABLE", "FTCCL_BACKEND_LIBRARY", "MEGATRON_SKIP_UNIFIED_MEMORY_BUILD",
        "MASTER_ADDR", "MASTER_PORT", "WORLD_SIZE", "LD_PRELOAD", "LD_LIBRARY_PATH", "PYTHONPATH",
        "PYTHONUNBUFFERED", "PYTHONNOUSERSITE", "FTCCL_RECOVERY_MODE", "FTCCL_PATCH_ENABLE",
        "FTCCL_BYPASS_ENABLE", "FTCCL_BYPASS_DIR", "FTCCL_BYPASS_WORLD_SIZE",
        "FTCCL_BYPASS_TRIGGER_AT_START", "FTCCL_BYPASS_VICTIM_MODE", "FTCCL_DETECT_ENABLE",
        "FTCCL_DETECT_CCLD_ENABLE", "FTCCL_HSDP_CONTROL_PORT", "FTCCL_FCCL_LIBRARY",
        "NCCL_ALGO", "NCCL_PROTO", "NCCL_DEBUG", "NCCL_DEBUG_SUBSYS", "NCCL_MAX_NCHANNELS",
        "NCCL_MIN_NCHANNELS", "NCCL_COLLNET_ENABLE", "NCCL_CCLD_ENABLE", "NCCL_NET_GDR_LEVEL",
        "NCCL_NET_GDR_READ", "RCCL_SDMA_COPY_ENABLE", "NCCL_IB_HCA", "NCCL_PXN_DISABLE",
        "RCCL_PXN_GPU_BALANCE", "NCCL_PLUGIN_P2P", "NCCL_SOCKET_IFNAME", "SHCA_DEBUG_MASK",
        "SHCA_CMR_LOG_LEVEL", "NCCL_NET_PLUGIN", "UCX_IB_NUM_PATHS", "C10D_USE_IPV6",
        "C10D_SOCKET_IFNAME", "HSA_FORCE_FINE_GRAIN_PCIE", "OMP_NUM_THREADS",
        "GLOG_minloglevel", "TORCHDYNAMO_DISABLE", "MEGATRON_HOME",
        "NVTE_FUSED_ATTN", "NVTE_UNFUSED_ATTN", "NVTE_FLASH_ATTN",
        "NVTE_DEBUG", "NVTE_DEBUG_LEVEL",
        "FTCCL_HSDP_RECOVERY_STRATEGY",
        "FTCCL_HSDP_DISABLE_MIDDLEWARE",
        "FTCCL_HSDP_SNAPSHOT_DEVICE",
    ]
    lines = ["#!/usr/bin/env bash", "set -euo pipefail"]
    if env_file.exists():
        lines.append(f"source {shlex.quote(str(env_file))}")
    if midware_env.exists():
        lines.append(f"source {shlex.quote(str(midware_env))}")
    lines.extend([
        "if [[ \"${FTCCL_RECOVERY_MODE:-}\" == \"hsdp\" ]]; then",
        "  unset FTCCL_BYPASS_DEAD_RANK",
        "fi",
    ])
    lines.append("unset CUDA_DEVICE_MAX_CONNECTIONS")
    for key in keep:
        value = base_env.get(key)
        if value is not None:
            lines.append(f"export {key}={shlex.quote(str(value))}")
    lines.extend([
        "if [[ \"${FTCCL_HSDP_DISABLE_MIDDLEWARE:-0}\" == \"1\" ]]; then",
        "  unset LD_PRELOAD",
        "  export FTCCL_PATCH_ENABLE=0",
        "  export PYTHONPATH=${MEGATRON_HOME}",
        "fi",
    ])
    lines.extend([
        "rank=${OMPI_COMM_WORLD_RANK:?}",
        "local_rank=${OMPI_COMM_WORLD_LOCAL_RANK:-0}",
        "node_rank=${OMPI_COMM_WORLD_NODE_RANK:-0}",
        "host=$(hostname)",
        "export RANK=${rank}",
        "export LOCAL_RANK=${local_rank}",
        "export NODE_RANK=${node_rank}",
        "if [[ -n \"${FTCCL_DCU_VISIBLE_DEVICES_ORDER:-}\" ]]; then",
        "  export HIP_VISIBLE_DEVICES=${FTCCL_DCU_VISIBLE_DEVICES_ORDER}",
        "fi",
        f"mkdir -p {shlex.quote(str(sync_dir))} {shlex.quote(str(log_dir))}",
        f"log_file={shlex.quote(str(log_dir))}/rank${{rank}}.log",
        f"proc_file={shlex.quote(str(sync_dir))}/rank_process.${{rank}}.json",
        f"exit_file={shlex.quote(str(sync_dir))}/rank_exit.${{rank}}",
        (
            f"setsid {shlex.join(command)} "
            "--local-rank \"${local_rank}\" "
            "> \"${log_file}\" 2>&1 &"
        ),
        "child=$!",
        "pgid=$(ps -o pgid= -p ${child} | tr -d ' ')",
        "tmp=${proc_file}.tmp.$$",
        "printf '{\"rank\":%s,\"host\":\"%s\",\"pid\":%s,\"pgid\":%s,\"local_rank\":%s,\"node_rank\":%s}\n' \"${rank}\" \"${host}\" \"${child}\" \"${pgid}\" \"${local_rank}\" \"${node_rank}\" > \"${tmp}\"",
        "mv \"${tmp}\" \"${proc_file}\"",
        "set +e",
        "wait ${child}",
        "status=$?",
        "printf '%s\n' ${status} > ${exit_file}.tmp.$$',",
    ])
    # Fix the intentionally simple line construction without shell quoting surprises.
    lines[-1] = "printf '%s\\n' ${status} > ${exit_file}.tmp.$$"
    lines.extend([
        "mv ${exit_file}.tmp.$$ ${exit_file}",
        "exit ${status}",
    ])
    worker.write_text("\n".join(lines) + "\n")
    worker.chmod(0o755)
    return worker


def launch_hostfile_ranks(args, *, command, base_env, sync_dir, log_dir, project_root, host_entries):
    slots_per_node = hostfile_slots_per_node(host_entries)
    worker = make_worker_script(command, base_env, sync_dir, log_dir, project_root)
    mpirun_log = (log_dir / "mpirun.log").open("wb")
    mpirun_env = os.environ.copy()
    # Do not preload the middleware into mpirun or into the shell that sources
    # env.sh. Each worker installs the middleware only after the training
    # conda environment is active, matching the original HCU launch pattern.
    mpirun_env.pop("LD_PRELOAD", None)
    mpirun_env.pop("PYTHONPATH", None)
    mpirun_env["PRTE_MCA_state_base_error_non_zero_exit"] = "0"
    mpirun_cmd = [
        "mpirun",
        "--hostfile", str(args.hostfile),
        "--map-by", f"ppr:{slots_per_node}:node",
        "--bind-to", "none",
        "--nooversubscribe",
        "--mca", "orte_abort_on_non_zero_status", "0",
        "--mca", "mpi_abort_on_nonzero_status", "0",
        "-np", str(args.world_size),
        str(worker),
    ]
    proc = subprocess.Popen(mpirun_cmd, cwd=project_root, env=mpirun_env, stdout=mpirun_log, stderr=subprocess.STDOUT, preexec_fn=os.setsid)
    handles = wait_for_remote_rank_handles(sync_dir, args.world_size, proc, args.timeout_seconds)
    return handles, proc, mpirun_log


def launch_local_ranks(args, *, command, base_env, megatron_home, log_dir):
    procs: dict[int, RankHandle] = {}
    logs = {}
    for rank in range(args.world_size):
        env = base_env.copy()
        env.update({"RANK": str(rank), "LOCAL_RANK": str(rank), "NODE_RANK": "0"})
        rank_command = command + [
            "--local-rank", str(rank),
        ]
        handle = (log_dir / f"rank{rank}.log").open("wb")
        logs[rank] = handle
        proc = subprocess.Popen(rank_command, cwd=megatron_home, env=env, stdout=handle, stderr=subprocess.STDOUT, preexec_fn=os.setsid)
        procs[rank] = RankHandle(rank=rank, proc=proc)
    return procs, logs


def main() -> int:
    args = parse_args()
    if args.failure_events < 1 and not args.no_kill:
        raise ValueError("--failure-events must be positive")
    if args.replica_closure_mode and args.ep <= 1:
        raise ValueError("--replica-closure-mode is only valid when --ep > 1")

    host_entries = parse_hostfile(args.hostfile)
    if host_entries:
        host_world = hostfile_world_size(host_entries)
        if args.world_size != host_world:
            raise ValueError(f"--world-size {args.world_size} does not match hostfile slots {host_world}")
        if args.master_addr == "127.0.0.1":
            args.master_addr = host_entries[0][0]

    event_count = 0 if args.no_kill else args.failure_events
    replicas = parse_csv(args.failure_replica, event_count, str)
    delays = parse_csv(args.failure_delays, event_count, float) if args.failure_delays else None
    rng = random.SystemRandom()
    midware_dir = Path(__file__).resolve().parents[1]
    project_root = midware_dir.parent
    megatron_home = Path(os.environ.get("MEGATRON_HOME", str(project_root / "Megatron-LM")))
    default_rccl = project_root / "custom-rccl-dtk-26.04" / "build" / "librccl.so"
    fccl_library = Path(os.environ.get("FTCCL_BACKEND_LIBRARY") or os.environ.get("FTCCL_FCCL_LIBRARY") or str(default_rccl))
    middleware_library = Path(os.environ.get("FTCCL_MIDWARE_LIBRARY", str(midware_dir / "build" / "libftccl_midware.so")))
    runtime_library_dirs = [fccl_library.parent]
    if conda_prefix := os.environ.get("CONDA_PREFIX"):
        runtime_library_dirs.append(Path(conda_prefix) / "lib")
    if dtk_gcvm_lib := os.environ.get("DTK_GCVM_LIB"):
        runtime_library_dirs.append(Path(dtk_gcvm_lib))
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
    base_env["MEGATRON_HOME"] = str(megatron_home)
    base_env.update({
        "MASTER_ADDR": args.master_addr,
        "MASTER_PORT": str(args.master_port),
        "WORLD_SIZE": str(args.world_size),
        "FTCCL_RECOVERY_MODE": "hsdp",
        "FTCCL_HSDP_RECOVERY_STRATEGY": args.recovery_strategy,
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
        "FTCCL_BACKEND_LIBRARY": str(fccl_library),
        "NCCL_ALGO": "Ring",
        "NCCL_PROTO": "SIMPLE",
        "NCCL_DEBUG": os.environ.get("NCCL_DEBUG", "WARN"),
        "PYTHONUNBUFFERED": "1",
        "TORCHDYNAMO_DISABLE": "1",
    })
    base_env["LD_PRELOAD"] = prepend_path(str(middleware_library), base_env.get("LD_PRELOAD"))
    for lib_dir in runtime_library_dirs:
        if lib_dir.exists():
            base_env["LD_LIBRARY_PATH"] = prepend_path(str(lib_dir), base_env.get("LD_LIBRARY_PATH"))
    base_env["PYTHONPATH"] = prepend_path(str(midware_dir / "python"), prepend_path(str(megatron_home), base_env.get("PYTHONPATH")))
    base_env.pop("CUDA_DEVICE_MAX_CONNECTIONS", None)

    procs: dict[int, RankHandle] = {}
    logs = {}
    launcher_proc: subprocess.Popen | None = None
    killed_original_ranks: set[int] = set()
    ctl_script = midware_dir / "scripts" / "ftccl_bypassctl.py"
    try:
        if host_entries:
            procs, launcher_proc, mpirun_log = launch_hostfile_ranks(args, command=command, base_env=base_env, sync_dir=sync_dir, log_dir=log_dir, project_root=project_root, host_entries=host_entries)
            logs["mpirun"] = mpirun_log
        else:
            procs, logs = launch_local_ranks(args, command=command, base_env=base_env, megatron_home=megatron_home, log_dir=log_dir)
        print(f"[hsdp-supervisor] launched world={args.world_size} hostfile={args.hostfile or 'local'} strategy={args.recovery_strategy} command={' '.join(command)}", flush=True)

        current_world_size = args.world_size
        for event_index in range(event_count):
            generation = event_index + 1
            clear_event_files(sync_dir)
            ctl_command = [
                sys.executable, str(ctl_script), "--sync-dir", str(sync_dir), "request",
                "--replica", replicas[event_index], "--world-size", str(current_world_size),
                "--generation", str(generation), "--source", "supervisor", "--reason", "hsdp-real-sigkill",
            ]
            if args.replica_closure_mode:
                ctl_command.extend(["--closure-mode", args.replica_closure_mode])
            subprocess.run(ctl_command, check=True)
            if event_index == 0:
                wait_for_marker(sync_dir / "middleware_ready", procs, args.timeout_seconds)
            armed_path = sync_dir / f"recovery_armed.{generation}"
            wait_for_marker(armed_path, active_processes(procs, killed_original_ranks), args.timeout_seconds)
            request = json.loads((sync_dir / "bypass_request.json").read_text())
            plan = read_canonical_plan(request, generation)
            armed_text = armed_path.read_text()
            armed = read_recovery_armed(json.loads(armed_text), plan)
            delay = delays[event_index] if delays else sample_random_delay(armed.iteration_durations, rng)
            print(
                f"[hsdp-supervisor] generation={generation} armed topology_hash={armed.topology_hash} "
                f"iteration_durations={list(armed.iteration_durations)} sampled_delay={delay:.6f}s "
                f"current_failed={list(plan.current_failed_ranks)} physical_failed={list(plan.physical_failed_ranks)}",
                flush=True,
            )
            time.sleep(delay)
            if armed_path.read_text() != armed_text:
                raise RuntimeError("recovery_armed changed before SIGKILL")
            kill_started_at = kill_replica_and_publish(plan, procs, sync_dir, timeout_seconds=args.timeout_seconds)
            recovery_started_at = time.monotonic()
            killed_original_ranks.update(plan.physical_failed_ranks)
            print(f"[hsdp-supervisor] generation={generation} kill_monotonic={kill_started_at:.6f} trigger_after_victims_exit=1", flush=True)
            wait_for_marker(sync_dir / f"recovery_ready.{generation}", active_processes(procs, killed_original_ranks), args.timeout_seconds)
            recovery_latency = time.monotonic() - recovery_started_at
            print(f"[hsdp-supervisor] generation={generation} recovery_latency={recovery_latency:.6f}s", flush=True)
            current_world_size = len(plan.survivors)

        deadline = time.monotonic() + args.timeout_seconds
        survivors = [rank for rank in procs if rank not in killed_original_ranks]
        completed: set[int] = set()
        while time.monotonic() < deadline:
            completed = completed_ranks(sync_dir)
            if set(survivors).issubset(completed):
                break
            if all(procs[rank].poll() is not None for rank in survivors):
                break
            time.sleep(0.5)
        else:
            raise TimeoutError(
                "timeout waiting for survivor training completion: "
                f"completed={sorted(completed)} survivors={survivors}"
            )

        exit_codes = {rank: proc.wait() for rank, proc in procs.items()}
        completed = completed_ranks(sync_dir)
        for rank in survivors:
            if rank in completed and exit_codes.get(rank) in (-signal.SIGKILL, -signal.SIGTERM, None):
                exit_codes[rank] = 0
        bad_survivors = {rank: exit_codes[rank] for rank in survivors if exit_codes[rank] != 0}
        bad_victims = {rank: exit_codes[rank] for rank in killed_original_ranks if exit_codes[rank] != -signal.SIGKILL}
        if bad_survivors or bad_victims:
            raise RuntimeError(f"unexpected exit codes survivors={bad_survivors} victims={bad_victims}; logs={log_dir}")
        label = "NO_KILL" if args.no_kill else "REAL_KILL"
        print(f"FTCCL_HSDP_{label}_PASS events={event_count} killed={sorted(killed_original_ranks)} exit_codes={exit_codes} logs={log_dir}", flush=True)
        return 0
    finally:
        for handle in logs.values():
            handle.close()
        for proc in procs.values():
            if proc.poll() is None:
                try:
                    proc.kill_group()
                except (ProcessLookupError, subprocess.CalledProcessError, RuntimeError):
                    pass
        if launcher_proc is not None and launcher_proc.poll() is None:
            try:
                os.killpg(os.getpgid(launcher_proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass


if __name__ == "__main__":
    sys.exit(main())
