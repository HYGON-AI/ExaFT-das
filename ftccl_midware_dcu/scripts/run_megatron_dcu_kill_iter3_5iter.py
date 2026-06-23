#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


DEFAULT_ROOT = Path("/public/home/scnethpc26107/sdr")
DEFAULT_WORK_ROOT = DEFAULT_ROOT / "temp" / "claude-115013" / "ftccl_megatron_kill_iter3"


def safe_rmtree(path: Path) -> None:
    resolved = path.resolve()
    if resolved == Path("/") or len(resolved.parts) < 5:
        raise ValueError(f"refuse to remove unsafe path: {resolved}")
    shutil.rmtree(resolved, ignore_errors=True)


def wait_for(path: Path, timeout_sec: int) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if path.exists():
            return True
        time.sleep(0.2)
    return False


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text)
    tmp.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a light Megatron BF16 mock-data FTCCL real-rank-kill experiment: "
            "5 iterations, pause after iteration 3, SIGKILL one rank, then continue survivors."
        )
    )
    parser.add_argument("--np", type=int, default=8, help="Single-node DP world size.")
    parser.add_argument("--kill-rank", type=int, default=7)
    parser.add_argument("--pause-iter", type=int, default=3)
    parser.add_argument("--train-iters", type=int, default=5)
    parser.add_argument("--master-addr", default="127.0.0.1")
    parser.add_argument("--master-port", default=os.environ.get("MASTER_PORT", "26333"))
    parser.add_argument("--timeout-sec", type=int, default=900)
    parser.add_argument("--work-root", default=str(DEFAULT_WORK_ROOT))
    parser.add_argument("--megatron-dir", default=str(DEFAULT_ROOT / "Megatron-LM"))
    parser.add_argument(
        "--midware-dir",
        default=str(Path(__file__).resolve().parents[1]),
        help="ftccl_midware_dcu directory.",
    )
    parser.add_argument(
        "--hip-visible-devices",
        default=os.environ.get("HIP_VISIBLE_DEVICES", "0,1,5,4,2,3,7,6"),
    )
    parser.add_argument("--seq-length", type=int, default=128)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--ffn-hidden-size", type=int, default=1024)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-attention-heads", type=int, default=4)
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--global-batch-size", type=int, default=8)
    parser.add_argument(
        "--after-bypass-global-batch-size",
        type=int,
        default=7,
        help="Must be divisible by micro_batch_size * survivor_dp_size for this pure-DP demo.",
    )
    parser.add_argument(
        "--no-error-propagation",
        action="store_true",
        help="Disable the planned recoverable NCCL error and rollback/retry exercise.",
    )
    return parser.parse_args()


def build_megatron_args(args: argparse.Namespace, rank: int, local_rank: int) -> list[str]:
    return [
        "python",
        "-u",
        str(Path(args.megatron_dir) / "pretrain_gpt.py"),
        "--rank",
        str(rank),
        "--world-size",
        str(args.np),
        "--local-rank",
        str(local_rank),
        "--dist-url",
        f"tcp://{args.master_addr}:{args.master_port}",
        "--transformer-impl",
        "local",
        "--use-mcore-models",
        "--tensor-model-parallel-size",
        "1",
        "--pipeline-model-parallel-size",
        "1",
        "--context-parallel-size",
        "1",
        "--num-layers",
        str(args.num_layers),
        "--hidden-size",
        str(args.hidden_size),
        "--ffn-hidden-size",
        str(args.ffn_hidden_size),
        "--num-attention-heads",
        str(args.num_attention_heads),
        "--seq-length",
        str(args.seq_length),
        "--max-position-embeddings",
        str(args.seq_length),
        "--micro-batch-size",
        str(args.micro_batch_size),
        "--global-batch-size",
        str(args.global_batch_size),
        "--train-iters",
        str(args.train_iters),
        "--lr",
        "1.0e-4",
        "--min-lr",
        "1.0e-5",
        "--lr-decay-style",
        "constant",
        "--lr-warmup-iters",
        "0",
        "--weight-decay",
        "0.01",
        "--clip-grad",
        "1.0",
        "--bf16",
        "--mock-data",
        "--tokenizer-type",
        "NullTokenizer",
        "--vocab-size",
        "8192",
        "--split",
        "99,1,0",
        "--no-create-attention-mask-in-dataloader",
        "--disable-bias-linear",
        "--attention-dropout",
        "0",
        "--hidden-dropout",
        "0",
        "--no-bias-gelu-fusion",
        "--no-bias-swiglu-fusion",
        "--no-bias-dropout-fusion",
        "--no-gradient-accumulation-fusion",
        "--eval-iters",
        "0",
        "--eval-interval",
        "1000",
        "--log-interval",
        "1",
        "--timing-log-level",
        "1",
        "--num-workers",
        "0",
    ]


def main() -> int:
    args = parse_args()
    if args.np <= 1:
        raise SystemExit("--np must be > 1")
    if args.kill_rank < 0 or args.kill_rank >= args.np:
        raise SystemExit(f"invalid --kill-rank {args.kill_rank} for --np {args.np}")
    survivor_count = args.np - 1
    if args.after_bypass_global_batch_size % (args.micro_batch_size * survivor_count) != 0:
        raise SystemExit(
            "--after-bypass-global-batch-size must be divisible by "
            f"micro_batch_size * survivor_count = {args.micro_batch_size * survivor_count}"
        )

    megatron_dir = Path(args.megatron_dir).resolve()
    midware_dir = Path(args.midware_dir).resolve()
    lib = midware_dir / "build" / "libftccl_midware.so"
    ctl_script = midware_dir / "scripts" / "ftccl_bypassctl.py"
    if not (megatron_dir / "pretrain_gpt.py").exists():
        raise SystemExit(f"missing Megatron-LM checkout: {megatron_dir}")
    if not lib.exists():
        raise SystemExit(f"missing middleware library: {lib}; build ftccl_midware_dcu first")
    if not ctl_script.exists():
        raise SystemExit(f"missing bypass control script: {ctl_script}")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    work_root = Path(args.work_root).resolve()
    sync_dir = work_root / "sync"
    log_dir = work_root / f"logs-{stamp}"
    safe_rmtree(sync_dir)
    safe_rmtree(log_dir)
    sync_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    ftccl_home = midware_dir.parent / "custom-rccl-dtk-26.04" / "build"
    launcher_env = os.environ.copy()
    ftccl_pythonpath = f"{midware_dir / 'python'}:{megatron_dir}:${{PYTHONPATH:-}}"
    ftccl_ld_library_path = (
        f"{ftccl_home}:{ftccl_home / 'lib'}:{ftccl_home / 'lib64'}:"
        "/public/software/compiler/dtk-26.04/dcc/gcvm/lib:${LD_LIBRARY_PATH:-}"
    )
    runtime_env = {
        "PYTHONPATH": ftccl_pythonpath,
        "LD_LIBRARY_PATH": ftccl_ld_library_path,
        "LD_PRELOAD": str(lib),
        "NCCL_ALGO": "Ring",
        "NCCL_PROTO": "SIMPLE",
        "NCCL_CCLD_ENABLE": "1",
        "NCCL_COLLNET_ENABLE": "0",
        "NCCL_DEBUG": os.environ.get("NCCL_DEBUG", "WARN"),
        "NCCL_NET_PLUGIN": os.environ.get("NCCL_NET_PLUGIN", "shca"),
        "RCCL_SDMA_COPY_ENABLE": "0",
        "TORCH_NCCL_ASYNC_ERROR_HANDLING": "0",
        "NCCL_ASYNC_ERROR_HANDLING": "0",
        "FTCCL_BYPASS_ENABLE": "1",
        "FTCCL_BYPASS_DIR": str(sync_dir),
        "FTCCL_BYPASS_WORLD_SIZE": str(args.np),
        "FTCCL_BYPASS_DEAD_RANK": str(args.kill_rank),
        "FTCCL_BYPASS_TRIGGER_AT_START": "0",
        "FTCCL_BYPASS_TRIGGER_DELAY_SEC": "0",
        "FTCCL_BYPASS_MIN_COMM_ORDINAL": "1",
        "FTCCL_BYPASS_VICTIM_MODE": "park",
        "FTCCL_BYPASS_TIMEOUT_SEC": "120",
        "FTCCL_BYPASS_PROPAGATE_ERROR_BEFORE_BYPASS": "0"
        if args.no_error_propagation
        else "1",
        "FTCCL_BYPASS_ABORT_ON_PROPAGATED_ERROR": "0",
        "FTCCL_DETECT_ENABLE": "0",
        "FTCCL_DETECT_CCLD_ENABLE": "0",
        "FTCCL_PATCH_ENABLE": "1",
        "FTCCL_PATCH_PAUSE_AFTER_ITER": str(args.pause_iter),
        "FTCCL_PATCH_GLOBAL_BATCH_SIZE_AFTER_BYPASS": str(args.after_bypass_global_batch_size),
        "FTCCL_PATCH_VICTIM_DATA_MODE": "keep",
        "FTCCL_PATCH_GRAD_COMPENSATION": "survivor_global_batch",
        "FTCCL_PATCH_ROLLBACK_ENABLE": "1",
        "FTCCL_PATCH_ROLLBACK_MAX_RETRIES": "1",
        "FTCCL_PATCH_ROLLBACK_TIMEOUT_SEC": "300",
        "FTCCL_LOG_LEVEL": os.environ.get("FTCCL_LOG_LEVEL", "1"),
        "FTCCL_PATCH_LOG_LEVEL": os.environ.get("FTCCL_PATCH_LOG_LEVEL", "1"),
    }
    launcher_env.update(
        {
            "WORLD_SIZE": str(args.np),
            "MASTER_ADDR": args.master_addr,
            "MASTER_PORT": str(args.master_port),
            "HIP_VISIBLE_DEVICES": args.hip_visible_devices,
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "HSA_FORCE_FINE_GRAIN_PCIE": "1",
            "OMP_NUM_THREADS": "1",
            "GPU_MAX_HW_QUEUES": "20",
            "PYTHONWARNINGS": "ignore",
            "TORCHDYNAMO_DISABLE": "1",
        }
    )

    procs: dict[int, subprocess.Popen] = {}
    log_files = {}

    print(
        "FTCCL_MEGATRON_DCU_KILL_ITER3_START "
        f"np={args.np} kill_rank={args.kill_rank} pause_iter={args.pause_iter} "
        f"train_iters={args.train_iters} sync_dir={sync_dir} log_dir={log_dir}",
        flush=True,
    )

    try:
        for rank in range(args.np):
            env = launcher_env.copy()
            env.update(
                {
                    "RANK": str(rank),
                    "LOCAL_RANK": str(rank),
                    "NODE_RANK": "0",
                    "OMPI_COMM_WORLD_RANK": str(rank),
                    "OMPI_COMM_WORLD_LOCAL_RANK": str(rank),
                    "OMPI_COMM_WORLD_SIZE": str(args.np),
                }
            )
            cmd = build_megatron_args(args, rank, rank)
            shell_cmd = (
                'eval "$($(command -v conda) shell.bash hook)" && '
                "conda activate ftccl && "
                "source /public/home/scnethpc26107/sdr/env.sh && "
                "conda activate ftccl && "
                "export PATH=/public/home/scnethpc26107/.conda/envs/ftccl/bin:${PATH} && "
                f"export PYTHONPATH={shlex.quote(runtime_env['PYTHONPATH'])} && "
                f"export LD_LIBRARY_PATH={shlex.quote(runtime_env['LD_LIBRARY_PATH'])} && "
                f"export LD_PRELOAD={shlex.quote(runtime_env['LD_PRELOAD'])} && "
                f"export TORCHDYNAMO_DISABLE={shlex.quote(env['TORCHDYNAMO_DISABLE'])} && "
                f"export HIP_VISIBLE_DEVICES={shlex.quote(env['HIP_VISIBLE_DEVICES'])} && "
                f"export NCCL_ALGO={shlex.quote(runtime_env['NCCL_ALGO'])} && "
                f"export NCCL_PROTO={shlex.quote(runtime_env['NCCL_PROTO'])} && "
                f"export NCCL_CCLD_ENABLE={shlex.quote(runtime_env['NCCL_CCLD_ENABLE'])} && "
                f"export NCCL_COLLNET_ENABLE={shlex.quote(runtime_env['NCCL_COLLNET_ENABLE'])} && "
                f"export NCCL_NET_PLUGIN={shlex.quote(runtime_env['NCCL_NET_PLUGIN'])} && "
                f"export RCCL_SDMA_COPY_ENABLE={shlex.quote(runtime_env['RCCL_SDMA_COPY_ENABLE'])} && "
                f"export TORCH_NCCL_ASYNC_ERROR_HANDLING={shlex.quote(runtime_env['TORCH_NCCL_ASYNC_ERROR_HANDLING'])} && "
                f"export NCCL_ASYNC_ERROR_HANDLING={shlex.quote(runtime_env['NCCL_ASYNC_ERROR_HANDLING'])} && "
                f"export FTCCL_BYPASS_ENABLE={shlex.quote(runtime_env['FTCCL_BYPASS_ENABLE'])} && "
                f"export FTCCL_BYPASS_DIR={shlex.quote(runtime_env['FTCCL_BYPASS_DIR'])} && "
                f"export FTCCL_BYPASS_WORLD_SIZE={shlex.quote(runtime_env['FTCCL_BYPASS_WORLD_SIZE'])} && "
                f"export FTCCL_BYPASS_DEAD_RANK={shlex.quote(runtime_env['FTCCL_BYPASS_DEAD_RANK'])} && "
                f"export FTCCL_BYPASS_TRIGGER_AT_START={shlex.quote(runtime_env['FTCCL_BYPASS_TRIGGER_AT_START'])} && "
                f"export FTCCL_BYPASS_MIN_COMM_ORDINAL={shlex.quote(runtime_env['FTCCL_BYPASS_MIN_COMM_ORDINAL'])} && "
                f"export FTCCL_BYPASS_VICTIM_MODE={shlex.quote(runtime_env['FTCCL_BYPASS_VICTIM_MODE'])} && "
                f"export FTCCL_BYPASS_TIMEOUT_SEC={shlex.quote(runtime_env['FTCCL_BYPASS_TIMEOUT_SEC'])} && "
                f"export FTCCL_BYPASS_PROPAGATE_ERROR_BEFORE_BYPASS={shlex.quote(runtime_env['FTCCL_BYPASS_PROPAGATE_ERROR_BEFORE_BYPASS'])} && "
                f"export FTCCL_BYPASS_ABORT_ON_PROPAGATED_ERROR={shlex.quote(runtime_env['FTCCL_BYPASS_ABORT_ON_PROPAGATED_ERROR'])} && "
                f"export FTCCL_DETECT_ENABLE={shlex.quote(runtime_env['FTCCL_DETECT_ENABLE'])} && "
                f"export FTCCL_DETECT_CCLD_ENABLE={shlex.quote(runtime_env['FTCCL_DETECT_CCLD_ENABLE'])} && "
                f"export FTCCL_PATCH_ENABLE={shlex.quote(runtime_env['FTCCL_PATCH_ENABLE'])} && "
                f"export FTCCL_PATCH_PAUSE_AFTER_ITER={shlex.quote(runtime_env['FTCCL_PATCH_PAUSE_AFTER_ITER'])} && "
                f"export FTCCL_PATCH_GLOBAL_BATCH_SIZE_AFTER_BYPASS={shlex.quote(runtime_env['FTCCL_PATCH_GLOBAL_BATCH_SIZE_AFTER_BYPASS'])} && "
                f"export FTCCL_PATCH_VICTIM_DATA_MODE={shlex.quote(runtime_env['FTCCL_PATCH_VICTIM_DATA_MODE'])} && "
                f"export FTCCL_PATCH_GRAD_COMPENSATION={shlex.quote(runtime_env['FTCCL_PATCH_GRAD_COMPENSATION'])} && "
                f"export FTCCL_PATCH_ROLLBACK_ENABLE={shlex.quote(runtime_env['FTCCL_PATCH_ROLLBACK_ENABLE'])} && "
                f"export FTCCL_PATCH_ROLLBACK_MAX_RETRIES={shlex.quote(runtime_env['FTCCL_PATCH_ROLLBACK_MAX_RETRIES'])} && "
                f"export FTCCL_PATCH_ROLLBACK_TIMEOUT_SEC={shlex.quote(runtime_env['FTCCL_PATCH_ROLLBACK_TIMEOUT_SEC'])} && "
                f"export FTCCL_LOG_LEVEL={shlex.quote(runtime_env['FTCCL_LOG_LEVEL'])} && "
                f"export FTCCL_PATCH_LOG_LEVEL={shlex.quote(runtime_env['FTCCL_PATCH_LOG_LEVEL'])} && "
                f"cd {shlex.quote(str(megatron_dir))} && "
                f"exec {shlex.join(cmd)}"
            )
            log_path = log_dir / f"rank{rank}.log"
            log_f = log_path.open("wb")
            log_files[rank] = log_f
            procs[rank] = subprocess.Popen(
                ["bash", "-lc", shell_cmd],
                cwd=str(megatron_dir),
                env=env,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                preexec_fn=os.setsid,
            )
            print(f"[supervisor] launched rank={rank} pid={procs[rank].pid}", flush=True)

        for rank in range(args.np):
            marker = sync_dir / f"pause_ready.{rank}.{args.pause_iter}"
            if not wait_for(marker, args.timeout_sec):
                codes = {r: p.poll() for r, p in procs.items()}
                raise TimeoutError(f"timeout waiting for {marker}; exit_codes={codes}")
            print(f"[supervisor] rank {rank} reached iteration {args.pause_iter}", flush=True)

        victim = procs[args.kill_rank]
        print(
            f"[supervisor] SIGKILL rank={args.kill_rank} pid={victim.pid} "
            f"pgid={os.getpgid(victim.pid)}",
            flush=True,
        )
        os.killpg(os.getpgid(victim.pid), signal.SIGKILL)

        ctl_cmd = [
            sys.executable,
            str(ctl_script),
            "--sync-dir",
            str(sync_dir),
            "request",
            "--rank",
            str(args.kill_rank),
            "--world-size",
            str(args.np),
            "--generation",
            "1",
            "--source",
            "supervisor",
            "--reason",
            "megatron-dcu-kill-iter3",
            "--mark-killed",
        ]
        if not args.no_error_propagation:
            ctl_cmd.append("--propagate-error")
        subprocess.run(ctl_cmd, check=True)
        write_atomic(sync_dir / f"continue_after_kill.{args.pause_iter}", "1\n")

        survivors = [rank for rank in range(args.np) if rank != args.kill_rank]
        deadline = time.monotonic() + args.timeout_sec
        while time.monotonic() < deadline:
            codes = {rank: proc.poll() for rank, proc in procs.items()}
            if all(codes[rank] is not None for rank in survivors):
                break
            time.sleep(1)
        else:
            codes = {rank: proc.poll() for rank, proc in procs.items()}
            raise TimeoutError(f"timeout waiting for survivors to finish: {codes}")

        for rank, proc in procs.items():
            if proc.poll() is None:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                time.sleep(1)
                if proc.poll() is None:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)

        exit_codes = {rank: proc.wait() for rank, proc in procs.items()}
        for f in log_files.values():
            f.close()

        combined = log_dir / "combined.log"
        with combined.open("w") as out:
            for rank in range(args.np):
                out.write(f"\n===== rank {rank} exit={exit_codes.get(rank)} =====\n")
                out.write((log_dir / f"rank{rank}.log").read_text(errors="replace"))

        bad_survivors = {
            rank: code for rank, code in exit_codes.items() if rank in survivors and code != 0
        }
        if bad_survivors:
            raise RuntimeError(f"survivor failures: {bad_survivors}; combined={combined}")
        if exit_codes.get(args.kill_rank) == 0:
            raise RuntimeError(f"victim exited cleanly unexpectedly; combined={combined}")

        text = combined.read_text(errors="replace")
        required = [
            f"continue_after_kill received iteration={args.pause_iter}",
            "activated survivor training view generation=1",
            "dataloader rebuilt generation=1",
            "[after training is done]",
        ]
        if not args.no_error_propagation:
            required.extend(
                [
                    "propagating recoverable ncclSystemError",
                    "caught recoverable communication error",
                    "rollback complete; retrying train_step",
                ]
            )
        missing = [pattern for pattern in required if pattern not in text]
        last_train_step = args.train_iters - 1
        missing.extend(
            str(sync_dir / f"train_step_done.{rank}.{last_train_step}")
            for rank in survivors
            if not (sync_dir / f"train_step_done.{rank}.{last_train_step}").exists()
        )
        if missing:
            raise RuntimeError(f"missing expected evidence {missing}; combined={combined}")

        print(
            "FTCCL_MEGATRON_DCU_KILL_ITER3_PASS "
            f"killed_rank={args.kill_rank} exit_codes={exit_codes} combined={combined}",
            flush=True,
        )
        return 0
    finally:
        for f in log_files.values():
            try:
                f.close()
            except Exception:
                pass
        for proc in procs.values():
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass


if __name__ == "__main__":
    raise SystemExit(main())
