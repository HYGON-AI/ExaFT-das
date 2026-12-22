#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Inject one real process failure; the migration supervisor independently recovers it."""
import dataclasses
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import run_megatron_hsdp_real_kill_demo as hsdp
from run_megatron_migration import migration


def build_plan(args):
    if any(getattr(args, name) != 1 for name in ("tp", "pp", "cp", "ep")):
        raise ValueError("migration demo currently supports TP/PP/CP/EP=1")
    hosts = hsdp.parse_hostfile(args.hostfile) if args.hostfile else ((socket.gethostname(), args.world_size),)
    slots = [(host, device) for host, count in hosts for device in range(count)]
    if len(slots) != args.world_size:
        raise ValueError("training hostfile does not match world size")
    rank = args.failure_rank if args.failure_rank is not None else args.world_size - 1
    if not 0 < rank < args.world_size:
        raise ValueError("failure rank must be a non-coordinator training rank")
    if args.spare_hostfile:
        spares = hsdp.parse_hostfile(args.spare_hostfile)
        if not spares:
            raise ValueError("spare hostfile is empty")
        spare = (spares[0][0], args.spare_device if args.spare_device is not None else 0)
    elif args.hostfile:
        raise ValueError("multi-node migration requires --spare-hostfile")
    else:
        spare = (socket.gethostname(), args.spare_device if args.spare_device is not None else args.world_size)
    if spare in slots:
        raise ValueError("spare placement overlaps training slots")
    if socket.gethostbyname(args.master_addr) != socket.gethostbyname(slots[0][0]):
        # Loopback is valid for a single-host demo, but never a remote rendezvous.
        if not (not args.hostfile and args.master_addr in ("localhost", "127.0.0.1")):
            raise ValueError("master address must identify the rank-0 training host")
    before = tuple(migration.Placement(r, host, device) for r, (host, device) in enumerate(slots))
    after = list(before)
    after[rank] = migration.Placement(rank, *spare, 1)
    plan = migration.MigrationPlan(1, args.snapshot_iteration, before, tuple(after), (rank,))
    plan.validate()
    if args.snapshot_iteration >= args.train_iters:
        raise ValueError("migration needs training steps after the committed snapshot")
    return plan


def compare_control(control, actual, world_size, train_iters):
    import numpy as np
    import torch

    def equal(left, right, path):
        if torch.is_tensor(left):
            assert torch.is_tensor(right) and left.dtype == right.dtype and left.shape == right.shape, path
            assert torch.equal(left, right), path
        elif isinstance(left, np.ndarray):
            assert isinstance(right, np.ndarray) and np.array_equal(left, right), path
        elif dataclasses.is_dataclass(left):
            assert type(left) is type(right), path
            for field in dataclasses.fields(left):
                equal(getattr(left, field.name), getattr(right, field.name), f"{path}.{field.name}")
        elif isinstance(left, dict):
            assert left.keys() == right.keys(), path
            for key in left:
                equal(left[key], right[key], f"{path}.{key}")
        elif isinstance(left, (tuple, list)):
            assert type(left) is type(right) and len(left) == len(right), path
            for i, (a, b) in enumerate(zip(left, right)):
                equal(a, b, f"{path}[{i}]")
        else:
            assert left == right, path

    assert migration.read_json(control / "result.json")["mode"] == "control"
    assert migration.read_json(actual / "result.json")["status"] == "PASS"
    for rank in range(world_size):
        expected = torch.load(control / f"final.{rank}.pt", map_location="cpu", weights_only=False)
        restored = torch.load(actual / f"final.{rank}.pt", map_location="cpu", weights_only=False)
        equal(expected, restored, f"rank{rank}")
        for iteration in range(1, train_iters + 1):
            name = f"local-loss.{rank}.{iteration}.json"
            assert migration.read_json(control / name) == migration.read_json(actual / name), name
    migration.write_json(actual / "comparison.json", {
        "status": "PASS", "control": str(control), "exact_all_rank_final_state": True,
        "exact_rank_local_losses": True, "world_size": world_size, "iterations": train_iters,
    })
    print("FTCCL_MIGRATION_E2E_PASS exact_state=1 exact_rank_local_losses=1", flush=True)


def main():
    parser = hsdp.create_parser(("migrate",))
    parser.description = __doc__
    parser.set_defaults(train_iters=12, transformer_impl="local", normalization="RMSNorm",
                        no_persist_layer_norm=True, untie_embeddings_and_output_weights=True)
    parser.add_argument("--spare-hostfile")
    parser.add_argument("--spare-device", type=int,
                        help="Physical spare device (default: 0 on spare host, or world size locally).")
    parser.add_argument("--snapshot-iteration", type=int, default=3)
    parser.add_argument("--failure-rank", type=int)
    parser.add_argument("--run-dir")
    parser.add_argument("--verify-state", action="store_true")
    parser.add_argument("--compare-with")
    parser.add_argument("--car-profile", help="Use CAR to choose checkpoint, bypass or migration after the fault.")
    args = parser.parse_args()
    if args.failure_events != 1 or args.failure_replica != "random":
        parser.error("migration demo uses one --failure-rank, not replica-removal events")
    if args.compare_with and (args.no_kill or not args.verify_state):
        parser.error("--compare-with requires a fault run and --verify-state")
    if args.car_profile and args.verify_state:
        parser.error("CAR cannot use the fixed-rank --verify-state observer")
    plan = build_plan(args)
    root = Path(args.run_dir or (Path(args.sync_dir) / "migration")).resolve()
    plan_file = root.with_name(root.name + ".plan.json")
    if root.exists() or plan_file.exists():
        raise FileExistsError(f"use a fresh migration run directory: {root}")
    root.parent.mkdir(parents=True, exist_ok=True)
    migration.write_json(plan_file, plan.to_dict())
    repo = Path(__file__).resolve().parents[2]
    training = hsdp.build_training_command(args, repo / "Megatron-LM")[2:]
    command = [sys.executable, str(Path(__file__).with_name("run_megatron_migration.py")),
               "--fault-mode", "--plan", str(plan_file), "--run-dir", str(root),
               "--master-addr", args.master_addr, "--master-port", str(args.master_port),
               "--timeout", str(args.timeout_seconds)]
    if args.no_kill:
        command.append("--no-fault")
    if args.verify_state:
        command.append("--verify-state")
    if args.car_profile:
        command += ["--car-profile", str(Path(args.car_profile).resolve())]
    command += ["--", *training]
    with root.with_name(root.name + ".supervisor.log").open("x") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            if not args.no_kill:
                deadline = time.monotonic() + args.timeout_seconds
                rank = plan.victims[0]
                while True:
                    if process.poll() is not None:
                        raise RuntimeError(f"migration supervisor exited before injection; see {log.name}")
                    armed = all((root / f"armed.{r}.json").exists() for r in range(plan.world_size))
                    step_file = root / f"step.{rank}.json"
                    if armed and step_file.exists() and migration.read_json(step_file)["iteration"] > plan.iteration:
                        break
                    if time.monotonic() >= deadline:
                        raise TimeoutError("training did not advance beyond the committed snapshot")
                    time.sleep(0.02)
                delay = float(args.failure_delays or 0)
                if delay < 0:
                    raise ValueError("failure delay must be nonnegative")
                time.sleep(delay)
                migration.write_json(root / f"kill.{rank}.0.json", {"source": "demo", "signal": signal.SIGKILL})
            status = process.wait(timeout=args.timeout_seconds)
            if status != 0:
                raise RuntimeError(f"migration supervisor failed ({status}); see {log.name}")
        finally:
            if process.poll() is None:
                migration.write_json(root / "stop.json", {})
                process.terminate()
                process.wait(timeout=15)
    if not args.no_kill:
        assert migration.read_json(root / f"exit.{plan.victims[0]}.0.json")["status"] == -signal.SIGKILL
    if args.compare_with:
        compare_control(Path(args.compare_with).resolve(), root, plan.world_size, args.train_iters)
    label = "FTCCL_CAR_DEMO_PASS" if args.car_profile else "FTCCL_MIGRATION_DEMO_PASS"
    print(f"{label} mode={'control' if args.no_kill else 'real-kill'} run={root}", flush=True)


if __name__ == "__main__":
    main()
