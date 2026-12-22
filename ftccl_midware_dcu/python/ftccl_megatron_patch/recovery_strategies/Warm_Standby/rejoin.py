# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Interrupt only the old communication generation on an FTCCL rejoin ticket."""

from concurrent.futures import ThreadPoolExecutor
from functools import wraps
import gc
from importlib import import_module
import threading
import time
from unittest.mock import patch

from .protocol import check_identity, read, record


def validate_rejoin(command, identity, plan):
    slot = identity["slot"]
    check_identity(slot, command["worker"]["slot"])
    check_identity(identity, command["worker"])
    if (plan["strategy"] != "Warm_Standby" or slot["rank"] not in plan["rejoin_ranks"]
            or slot["rank"] in plan["failed_ranks"] or command["generation"] != slot["generation"] + 1
            or command["generation"] != plan["generation"] or time.time_ns() >= command["expires_ns"]):
        raise ValueError("stale or misrouted rejoin")


def watch_training(resident, spec, train, ready):
    import torch.distributed as dist
    from megatron.bridge.training.utils.checkpoint_utils import read_train_state

    directory = resident.directory
    ticket = directory / "rejoin.json"
    stop = threading.Event()
    at_boundary = threading.Event()
    loop = import_module("megatron.bridge.training.train")
    native_log = loop.training_log
    iteration = 0

    @wraps(native_log)
    def synchronized_log(*args, **kwargs):
        # Do not enqueue a new RCCL collective until all ranks finished their update.
        # The existing rendezvous store runs on the CPU, independently of the HCU.
        nonlocal iteration
        iteration += 1
        at_boundary.set()
        try:
            store = dist.distributed_c10d._get_default_store()
            arrived = store.add("ftccl/updates", 1)
            while arrived < iteration * spec["world"]:
                if watcher.done():
                    watcher.result()
                    raise RuntimeError("FTCCL rejoin at update boundary")
                time.sleep(0.005)
                arrived = int(store.get("ftccl/updates"))
        finally:
            at_boundary.clear()
        return native_log(*args, **kwargs)

    def interrupt():
        while not stop.wait(0.05):
            if ticket.exists():
                command = read(ticket)
                validate_rejoin(command, resident.identity, read(directory.parent / "plan.json"))
                record(directory / "events.jsonl", "REJOIN_RECEIVED", worker=resident.identity)
                # The training thread can be waiting inside a collective with the lost rank.
                if not at_boundary.is_set() and dist.is_initialized():
                    dist.distributed_c10d._abort_process_group()
                return command

    with ThreadPoolExecutor(max_workers=1) as pool:
        watcher = None

        def begin():
            nonlocal watcher
            ready()
            watcher = pool.submit(interrupt)

        try:
            with patch.object(loop, "training_log", synchronized_log):
                train(directory, spec, begin)
            return None
        except Exception as error:
            # Bridge has unwound _pretrain, aborted its async writer and cleared global state.
            if watcher is None or not (ticket.exists() or isinstance(error, dist.DistError)):
                raise
            command = watcher.result(timeout=spec["ttl"])
            if dist.is_initialized():
                raise RuntimeError("previous process group still initialized") from error
            record(directory / "events.jsonl", "GROUP_CLOSED", reason=type(error).__name__)
        finally:
            stop.set()
    read_train_state.cache_clear()
    gc.collect()
    return command
