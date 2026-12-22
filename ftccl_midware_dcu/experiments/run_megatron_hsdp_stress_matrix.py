#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
import time


@dataclass(frozen=True)
class ModelConfig:
    num_layers: int
    hidden_size: int
    ffn_hidden_size: int
    num_attention_heads: int
    seq_length: int
    vocab_size: int


SMALL_MODEL = ModelConfig(2, 128, 512, 4, 64, 4096)
LARGE_MODEL = ModelConfig(8, 768, 3072, 12, 512, 4096)


@dataclass(frozen=True)
class MatrixCase:
    code: str
    tp: int
    pp: int
    cp: int
    ep: int
    outer: int
    recoverable: bool
    use_tp_pp_dp_mapping: bool = False

    @property
    def sequence_parallel(self) -> bool:
        return self.tp > 1 and self.ep > 1

    @property
    def untie_embeddings(self) -> bool:
        return self.pp > 1


@dataclass(frozen=True)
class RunSpec:
    name: str
    kind: str
    case: MatrixCase
    model: ModelConfig
    train_iters: int
    no_kill: bool
    failure_events: int = 0
    closure_mode: str | None = None


def matrix_cases() -> tuple[MatrixCase, ...]:
    return (
        MatrixCase("1111", 1, 1, 1, 1, 4, True),
        MatrixCase("2111", 2, 1, 1, 1, 2, True),
        MatrixCase("1211", 1, 2, 1, 1, 2, True, True),
        MatrixCase("1121", 1, 1, 2, 1, 2, True),
        MatrixCase("2211", 2, 2, 1, 1, 2, True, True),
        MatrixCase("2121", 2, 1, 2, 1, 2, True),
        MatrixCase("1221", 1, 2, 2, 1, 2, True),
        MatrixCase("2221", 2, 2, 2, 1, 2, False),
        MatrixCase("1112", 1, 1, 1, 2, 2, True),
        MatrixCase("2112", 2, 1, 1, 2, 2, True),
        MatrixCase("1212", 1, 2, 1, 2, 2, True),
        MatrixCase("1122", 1, 1, 2, 2, 2, True),
        MatrixCase("2212", 2, 2, 1, 2, 1, False),
        MatrixCase("2122", 2, 1, 2, 2, 2, True),
        MatrixCase("1222", 1, 2, 2, 2, 2, True),
        MatrixCase("2222", 2, 2, 2, 2, 1, False),
    )


def small_run_specs(*, repeats: int = 5) -> tuple[RunSpec, ...]:
    if repeats != 5:
        raise ValueError("the balanced matrix requires exactly five repeats")
    runs: list[RunSpec] = []
    for case in matrix_cases():
        runs.append(
            RunSpec(f"small_{case.code}_baseline", "baseline", case, SMALL_MODEL, 20, True)
        )
        if not case.recoverable:
            runs.append(
                RunSpec(
                    f"small_{case.code}_no_redundancy",
                    "no_redundancy",
                    case,
                    SMALL_MODEL,
                    50,
                    True,
                )
            )
            continue
        modes = (None,) * repeats
        if case.ep > 1:
            modes = ("strict", "strict", "strict", "expand", "expand")
        for repeat, mode in enumerate(modes, start=1):
            mode_suffix = f"_{mode}" if mode else ""
            runs.append(
                RunSpec(
                    f"small_{case.code}{mode_suffix}_recovery_{repeat:02d}",
                    "recovery",
                    case,
                    SMALL_MODEL,
                    50,
                    False,
                    failure_events=3 if case.code == "1111" else 1,
                    closure_mode=mode,
                )
            )
    return tuple(runs)


def large_run_specs() -> tuple[RunSpec, ...]:
    by_code = {case.code: case for case in matrix_cases()}
    return (
        RunSpec("large_2211_recovery", "large", by_code["2211"], LARGE_MODEL, 20, False, 1),
        RunSpec("large_2122_strict_recovery", "large", by_code["2122"], LARGE_MODEL, 20, False, 1, "strict"),
        RunSpec("large_1222_strict_recovery", "large", by_code["1222"], LARGE_MODEL, 20, False, 1, "strict"),
        RunSpec("large_2222_no_kill", "large", by_code["2222"], LARGE_MODEL, 20, True),
    )


def build_launcher_command(
    run: RunSpec,
    *,
    launcher: Path,
    world_size: int,
    master_port: int,
    run_dir: Path,
) -> list[str]:
    case = run.case
    model = run.model
    command = [
        sys.executable,
        str(launcher),
        "--world-size", str(world_size),
        "--tp", str(case.tp),
        "--pp", str(case.pp),
        "--cp", str(case.cp),
        "--ep", str(case.ep),
        "--num-distributed-optimizer-instances", str(case.outer),
        "--num-layers", str(model.num_layers),
        "--hidden-size", str(model.hidden_size),
        "--ffn-hidden-size", str(model.ffn_hidden_size),
        "--num-attention-heads", str(model.num_attention_heads),
        "--seq-length", str(model.seq_length),
        "--vocab-size", str(model.vocab_size),
        "--train-iters", str(run.train_iters),
        "--timeout-seconds", "900",
        "--master-port", str(master_port),
        "--sync-dir", str(run_dir / "sync"),
        "--log-dir", str(run_dir / "ranks"),
    ]
    if case.ep > 1:
        command.extend(("--num-experts", "4"))
    if case.sequence_parallel:
        command.append("--sequence-parallel")
    if case.untie_embeddings:
        command.append("--untie-embeddings-and-output-weights")
    if case.use_tp_pp_dp_mapping:
        command.append("--use-tp-pp-dp-mapping")
    if run.closure_mode:
        command.extend(("--replica-closure-mode", run.closure_mode))
    if run.no_kill:
        command.append("--no-kill")
    else:
        command.extend(
            (
                "--failure-events", str(run.failure_events),
                "--failure-replica", "random",
            )
        )
    return command


def _sample_gpu_memory() -> tuple[int, int]:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    values = [int(line.strip()) for line in result.stdout.splitlines() if line.strip()]
    return max(values, default=0), sum(values)


def _monitor_memory(stop: threading.Event, peaks: dict[str, int]) -> None:
    while not stop.wait(0.5):
        try:
            per_gpu, total = _sample_gpu_memory()
        except (OSError, subprocess.SubprocessError, ValueError):
            continue
        peaks["max_gpu_memory_mib"] = max(peaks["max_gpu_memory_mib"], per_gpu)
        peaks["total_gpu_memory_mib"] = max(peaks["total_gpu_memory_mib"], total)


def _parse_run_result(run: RunSpec, run_dir: Path, output: str) -> dict:
    rank0_path = run_dir / "ranks" / "rank0.log"
    rank0 = rank0_path.read_text(errors="replace") if rank0_path.exists() else ""
    sampled_delays = [float(value) for value in re.findall(r"sampled_delay=([0-9.]+)s", output)]
    physical_failed_ranks = [
        [int(rank.strip()) for rank in value.split(",") if rank.strip()]
        for value in re.findall(r"physical_failed=\[([^]]*)\]", output)
    ]
    fault_iterations = [int(value) for value in re.findall(r"recoverable collective error at iteration=(\d+)", rank0)]
    shrink = [
        [int(old), int(new)]
        for old, new in re.findall(r"HSDP generation=\d+ shrinking (\d+)->(\d+)", rank0)
    ]
    recovery_latencies = [
        float(value) for value in re.findall(r"recovery_latency=([0-9.]+)s", output)
    ]
    return {
        "sampled_delays_seconds": sampled_delays,
        "physical_failed_ranks": physical_failed_ranks,
        "fault_iterations": fault_iterations,
        "shrink": shrink,
        "recovery_latencies_seconds": recovery_latencies,
    }


def completed_run_names(summary_path: Path) -> set[str]:
    if not summary_path.exists():
        return set()
    completed = set()
    for line in summary_path.read_text().splitlines():
        if line.strip():
            completed.add(str(json.loads(line)["name"]))
    return completed


def available_run_dir(base: Path) -> Path:
    if not base.exists():
        return base
    attempt = 1
    while True:
        candidate = base.with_name(f"{base.name}_retry_{attempt:02d}")
        if not candidate.exists():
            return candidate
        attempt += 1


def _port_pair_available(port: int) -> bool:
    sockets = []
    try:
        for candidate in (port, port + 1):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sockets.append(sock)
            sock.bind(("127.0.0.1", candidate))
        return True
    except OSError:
        return False
    finally:
        for sock in sockets:
            sock.close()


def find_free_port_pair(start_port: int) -> int:
    for port in range(start_port, 65535, 2):
        if _port_pair_available(port):
            return port
    raise RuntimeError(f"no free master/control port pair at or above {start_port}")


def execute_run(run: RunSpec, command: list[str], run_dir: Path) -> dict:
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    supervisor_log = run_dir / "supervisor.log"
    peaks = {"max_gpu_memory_mib": 0, "total_gpu_memory_mib": 0}
    stop = threading.Event()
    monitor = threading.Thread(target=_monitor_memory, args=(stop, peaks), daemon=True)
    started = time.time()
    with supervisor_log.open("w") as output:
        process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, text=True)
        monitor.start()
        return_code = process.wait()
    stop.set()
    monitor.join(timeout=2)
    rendered = supervisor_log.read_text(errors="replace")
    result = {
        "name": run.name,
        "kind": run.kind,
        "case": asdict(run.case),
        "model": asdict(run.model),
        "train_iters": run.train_iters,
        "failure_events": run.failure_events,
        "closure_mode": run.closure_mode,
        "return_code": return_code,
        "duration_seconds": time.time() - started,
        **peaks,
        **_parse_run_result(run, run_dir, rendered),
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if return_code:
        raise RuntimeError(f"{run.name} failed with exit code {return_code}; log={supervisor_log}")
    return result


def parse_args():
    parser = argparse.ArgumentParser(description="Run the TP/PP/CP/EP HSDP stress matrix.")
    parser.add_argument("--phase", choices=("small", "large", "all"), default="all")
    parser.add_argument("--case", action="append", dest="cases")
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--start-port", type=int, default=34000)
    parser.add_argument("--results-dir", default="/tmp/ftccl_hsdp_stress")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.world_size != 8:
        raise ValueError("this {1,2} stress matrix is defined for the available 8-GPU host")
    runs = []
    if args.phase in ("small", "all"):
        runs.extend(small_run_specs())
    if args.phase in ("large", "all"):
        runs.extend(large_run_specs())
    if args.cases:
        selected = set(args.cases)
        unknown = selected - {case.code for case in matrix_cases()}
        if unknown:
            raise ValueError(f"unknown cases: {sorted(unknown)}")
        runs = [run for run in runs if run.case.code in selected]

    midware_dir = Path(__file__).resolve().parents[1]
    launcher = midware_dir / "scripts" / "run_megatron_hsdp_real_kill_demo.py"
    results_dir = Path(args.results_dir)
    if not args.dry_run:
        results_dir.mkdir(parents=True, exist_ok=args.resume)
    summary_path = results_dir / "summary.jsonl"
    completed = completed_run_names(summary_path) if args.resume else set()

    for index, run in enumerate(runs):
        if run.name in completed:
            print(f"[{index + 1}/{len(runs)}] {run.name}: already passed", flush=True)
            continue
        base_run_dir = results_dir / run.name
        run_dir = available_run_dir(base_run_dir) if args.resume else base_run_dir
        master_port = find_free_port_pair(args.start_port + index * 2)
        command = build_launcher_command(
            run,
            launcher=launcher,
            world_size=args.world_size,
            master_port=master_port,
            run_dir=run_dir,
        )
        print(f"[{index + 1}/{len(runs)}] {run.name}: {' '.join(command)}", flush=True)
        if args.dry_run:
            continue
        result = execute_run(run, command, run_dir)
        with summary_path.open("a") as summary:
            summary.write(json.dumps(result, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
