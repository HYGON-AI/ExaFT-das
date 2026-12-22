#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text)
    tmp.replace(path)


def read_int(path: Path, default: int) -> int:
    try:
        return int(path.read_text().strip())
    except Exception:
        return default


def parse_rank_list(raw: str | None) -> list[int]:
    if not raw:
        return []
    return sorted({int(item) for item in raw.split(",") if item.strip() != ""})


def parse_survivors(raw: str | None, world_size: int, failed_ranks: list[int]) -> list[int]:
    if raw:
        return parse_rank_list(raw)
    failed = set(failed_ranks)
    return [rank for rank in range(world_size) if rank not in failed]


def next_generation(sync_dir: Path, requested: int | None) -> int:
    if requested is not None:
        return requested
    return read_int(sync_dir / "generation", 0) + 1


def publish_physical_request(args, failed_ranks: list[int]) -> int:
    sync_dir = Path(args.sync_dir)
    sync_dir.mkdir(parents=True, exist_ok=True)
    if not failed_ranks:
        raise SystemExit("physical request requires at least one failed rank")
    for rank in failed_ranks:
        if rank < 0 or rank >= args.world_size:
            raise SystemExit(f"invalid failed rank {rank} for world size {args.world_size}")

    generation = next_generation(sync_dir, args.generation)
    survivors = parse_survivors(args.survivors, args.world_size, failed_ranks)
    overlap = sorted(set(failed_ranks) & set(survivors))
    if overlap:
        raise SystemExit(f"failed ranks {overlap} must not be in survivors={survivors}")
    failed_rank = failed_ranks[0]

    request = {
        "schema": "ftccl.bypass.v1",
        "generation": generation,
        "failed_rank": failed_rank,
        "failed_ranks": failed_ranks,
        "mode": "hsdp" if len(failed_ranks) > 1 else "dp",
        "world_size": args.world_size,
        "survivors": survivors,
        "source": args.source,
        "reason": args.reason,
        "created_at_unix": time.time(),
        "mark_killed": args.mark_killed,
        "propagate_error_before_bypass": args.propagate_error,
    }

    write_atomic(sync_dir / "bypass_request.json", json.dumps(request, indent=2, sort_keys=True) + "\n")
    write_atomic(sync_dir / "failed_rank", f"{failed_rank}\n")
    write_atomic(sync_dir / "failed_ranks", ",".join(str(rank) for rank in failed_ranks) + "\n")
    write_atomic(sync_dir / "survivors", ",".join(str(rank) for rank in survivors) + "\n")
    write_atomic(sync_dir / "generation", f"{generation}\n")
    write_atomic(sync_dir / "trigger", "1\n")
    if args.mark_killed:
        for rank in failed_ranks:
            write_atomic(sync_dir / f"killed.{rank}", f"{rank}\n")
    if args.propagate_error:
        write_atomic(sync_dir / "propagate_error", "1\n")

    print(
        "FTCCL_BYPASS_REQUEST "
        f"generation={generation} failed_ranks={failed_ranks} survivors={survivors} "
        f"sync_dir={sync_dir} mark_killed={args.mark_killed}",
        flush=True,
    )
    return 0


def publish_replica_request(args) -> int:
    sync_dir = Path(args.sync_dir)
    sync_dir.mkdir(parents=True, exist_ok=True)
    if args.mark_killed:
        raise SystemExit("--mark-killed cannot be used with unresolved --replica requests")
    generation = next_generation(sync_dir, args.generation)
    request = {
        "schema": "ftccl.bypass.v1",
        "generation": generation,
        "mode": "hsdp",
        "requested_replica": args.replica,
        "closure_mode": args.closure_mode,
        "closure_mode_explicit": args.closure_mode is not None,
        "world_size": args.world_size,
        "source": args.source,
        "reason": args.reason,
        "created_at_unix": time.time(),
        "propagate_error_before_bypass": args.propagate_error,
    }
    for key in ("tp", "pp", "cp", "ep", "outer"):
        value = getattr(args, key, None)
        if value is not None:
            request[key] = value
    write_atomic(sync_dir / "bypass_request.json", json.dumps(request, indent=2, sort_keys=True) + "\n")
    if args.propagate_error:
        write_atomic(sync_dir / "propagate_error", "1\n")
    print(
        "FTCCL_HSDP_REPLICA_REQUEST_PENDING "
        f"generation={generation} requested_replica={args.replica} "
        f"closure_mode={args.closure_mode or 'default'} sync_dir={sync_dir}",
        flush=True,
    )
    return 0


def publish_request(args) -> int:
    failed_ranks = parse_rank_list(args.failed_ranks)
    if failed_ranks:
        return publish_physical_request(args, failed_ranks)
    if args.rank is not None:
        return publish_physical_request(args, [args.rank])
    if args.replica is not None:
        return publish_replica_request(args)
    raise SystemExit("request requires --rank, --failed-ranks, or --replica")


def show_status(args) -> int:
    sync_dir = Path(args.sync_dir)
    names = [
        "bypass_request.json",
        "trigger",
        "failed_rank",
        "failed_ranks",
        "survivors",
        "generation",
        "propagate_error",
    ]
    for name in names:
        path = sync_dir / name
        if path.exists():
            print(f"== {path} ==")
            print(path.read_text().rstrip())

    markers = sorted(
        path.name
        for path in sync_dir.glob("*")
        if path.name.startswith(
            (
                "killed.",
                "prepare.",
                "activate.",
                "rollback_",
                "comm_error.",
                "detected_fault.",
                "probe.",
            )
        )
    )
    if markers:
        print("== markers ==")
        for marker in markers:
            print(marker)
    return 0


def clear_request(args) -> int:
    sync_dir = Path(args.sync_dir)
    for name in (
        "bypass_request.json",
        "trigger",
        "failed_rank",
        "failed_ranks",
        "survivors",
        "generation",
        "propagate_error",
    ):
        try:
            (sync_dir / name).unlink()
        except FileNotFoundError:
            pass
    for pattern in (
        "probe.*",
        "detected_fault.*",
        "killed.*",
        "prepare.*",
        "activate.*",
        "comm_error.*",
        "error_propagated.*",
    ):
        for path in sync_dir.glob(pattern):
            try:
                path.unlink()
            except FileNotFoundError:
                pass
    print(f"FTCCL_BYPASS_REQUEST_CLEARED sync_dir={sync_dir}", flush=True)
    return 0


def parse_args():
    parser = argparse.ArgumentParser(description="Publish or inspect FTCCL bypass requests.")
    parser.add_argument(
        "--sync-dir",
        default=os.environ.get("FTCCL_BYPASS_DIR", "/tmp/ftccl_bypass"),
        help="Shared bypass control directory.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    request = subparsers.add_parser("request", help="Publish a bypass request.")
    request.add_argument("--rank", type=int, help="Parent DP rank to bypass; preserved for DP compatibility.")
    request.add_argument("--failed-ranks", help="Comma-separated parent ranks to bypass for HSDP physical tests.")
    request.add_argument(
        "--replica",
        help="Logical HSDP replica id or random; Python middleware resolves it to physical ranks.",
    )
    request.add_argument("--closure-mode", choices=["strict", "expand"], help="HSDP replica closure mode; valid only when EP > 1.")
    request.add_argument("--tp", type=int, default=1, help="Optional metadata for standalone inspection; Megatron args win in training.")
    request.add_argument("--pp", type=int, default=1, help="Optional metadata for standalone inspection; Megatron args win in training.")
    request.add_argument("--cp", type=int, default=1, help="Optional metadata for standalone inspection; Megatron args win in training.")
    request.add_argument("--ep", type=int, default=1, help="Optional metadata for standalone inspection; Megatron args win in training.")
    request.add_argument("--outer", type=int, default=1, help="Optional metadata for standalone inspection; Megatron args win in training.")
    request.add_argument("--world-size", type=int, default=int(os.environ.get("WORLD_SIZE", "8")))
    request.add_argument("--generation", type=int)
    request.add_argument("--survivors", help="Comma-separated survivor parent ranks for physical requests.")
    request.add_argument("--source", default="manual", choices=["manual", "supervisor", "detector"])
    request.add_argument("--reason", default="operator-request")
    request.add_argument(
        "--mark-killed",
        action="store_true",
        help="Also publish killed.<rank>; only valid after physical ranks are known.",
    )
    request.add_argument(
        "--propagate-error",
        action="store_true",
        help="Ask higher layers to exercise recoverable communication error/rollback path.",
    )
    request.set_defaults(func=publish_request)

    status = subparsers.add_parser("status", help="Print the current bypass request and markers.")
    status.set_defaults(func=show_status)

    clear = subparsers.add_parser("clear", help="Remove the current request files.")
    clear.set_defaults(func=clear_request)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
