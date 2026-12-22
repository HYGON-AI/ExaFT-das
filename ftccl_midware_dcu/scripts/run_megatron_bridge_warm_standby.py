#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Start an explicitly selected FTCCL Warm_Standby supervisor or its node agent."""

import argparse
import math
import os
from pathlib import Path
import re
import signal
import socket
import sys


def placement(value):
    match = re.fullmatch(r"([a-zA-Z0-9_-]+):([0-9]+)", value)
    if not match:
        raise argparse.ArgumentTypeError("expected HOST:DEVICE")
    return match[1], int(match[2])


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--recovery-strategy", choices=("Warm_Standby",), required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--node-dir", type=Path)
    mode.add_argument("--worker-dir", type=Path)
    parser.add_argument("--job-id", default=os.getenv("SLURM_JOB_ID"))
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--lease-dir", type=Path)
    parser.add_argument("--worker", dest="workers", type=placement, action="append", metavar="HOST:DEVICE")
    parser.add_argument("--standby", action="append", metavar="RANK@HOST:DEVICE")
    parser.add_argument("--prepare-script", help="blocking launcher, invoked as SCRIPT HOST DEVICE WORKER_DIR")
    parser.add_argument("--health-script", help="called on the assigned device with WORKER_DIR")
    parser.add_argument("--control-addr", default=socket.gethostname())
    parser.add_argument("--master-port", type=int, default=29500)
    parser.add_argument("--ready-timeout", type=float, default=300)
    parser.add_argument("--activation-timeout", type=float, default=30)
    parser.add_argument("--heartbeat-timeout", type=float, default=20)
    parser.add_argument("--cold-start", action="store_true", help="control experiment, request spare after failure")
    parser.add_argument("recipe", nargs="?")
    parser.add_argument("recipe_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.node_dir or args.worker_dir:
        return args
    if not all((args.job_id, args.workers, args.standby, args.run_dir, args.lease_dir,
                args.prepare_script, args.recipe)):
        parser.error("provide job, worker(s), standby, run-dir, lease-dir, prepare-script and recipe")
    if not 0 < args.master_port < 65535 or not all(math.isfinite(t) and t > 0 for t in (
            args.ready_timeout, args.activation_timeout, args.heartbeat_timeout)):
        parser.error("invalid rendezvous port or timeout")
    args.spares = {}
    for value in args.standby:
        rank, _, target = value.partition("@")
        if not rank.isdecimal() or int(rank) >= len(args.workers) or int(rank) in args.spares:
            parser.error("standby must name a distinct training rank")
        try:
            args.spares[int(rank)] = placement(target)
        except argparse.ArgumentTypeError as exc:
            parser.error(str(exc))
    slots = [*args.workers, *args.spares.values()]
    if len(set(slots)) != len(slots):
        parser.error("duplicate host/device allocation")
    args.run_dir = args.run_dir.resolve()
    args.lease_dir = args.lease_dir.resolve()
    args.prepare_script = str(Path(args.prepare_script).resolve(strict=True))
    return args


def main():
    args = parse_args(sys.argv[1:])
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
    from ftccl_megatron_patch.recovery_strategies.Warm_Standby import runtime, worker

    def interrupt(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupt)
    if args.node_dir:
        worker.supervise_child(args.node_dir)
    elif args.worker_dir:
        worker.work(args.worker_dir)
    else:
        runtime.run(args)


if __name__ == "__main__":
    main()
