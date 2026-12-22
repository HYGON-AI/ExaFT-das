# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Interrupt the old communication generation after a confirmed worker failure."""
import threading
from concurrent.futures import ThreadPoolExecutor

from . import migration


def interrupt_communicators():
    import torch
    import torch.distributed as dist
    from torch.distributed.distributed_c10d import _world

    # Do not unregister c10d groups while the training thread is unwinding.
    # Each PyTorch abort waits on a C++ thread; a Python-side NCCL group does not
    # group those calls. Start all aborts before waiting on device-wide cleanup.
    backends = []
    for group in tuple(_world.pg_names):
        try:
            backend = group._get_backend(torch.device("cuda"))
        except RuntimeError:
            continue  # CPU-only groups have no CUDA backend.
        if isinstance(backend, dist.ProcessGroupNCCL) and backend not in backends:
            backends.append(backend)
    if backends:
        with ThreadPoolExecutor(max_workers=len(backends), thread_name_prefix="ftccl-abort") as pool:
            pending = [pool.submit(backend.abort) for backend in backends]
            for future in pending:
                future.result()


class FaultWatcher:
    def __init__(self, root, plan, rank, interrupt=interrupt_communicators):
        self.root, self.plan, self.rank = root, plan, rank
        self.interrupt = interrupt
        self.stopped = threading.Event()
        self.detected = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._watch, name="ftccl-migration-fault", daemon=True)

    def start(self):
        self.thread.start()

    def _watch(self):
        try:
            while not self.stopped.wait(0.02):
                path = self.root / "fault.json"
                if not path.exists():
                    continue
                record = migration.read_json(path)
                if (record["generation"] != self.plan.generation
                        or record["iteration"] != self.plan.iteration
                        or tuple(record["failed_ranks"]) != self.plan.victims):
                    raise ValueError("fault does not match the committed migration plan")
                self.detected.set()
                self.interrupt()
                migration.write_json(self.root / f"interrupted.{self.rank}.json", {
                    "rank": self.rank, "generation": self.plan.generation,
                })
                return
        except Exception as exc:
            self.error = exc

    def check(self):
        if self.error is not None:
            raise RuntimeError("migration communicator interruption failed") from self.error
        return self.detected.is_set()

    def close(self):
        self.stopped.set()
        self.thread.join(timeout=30)
        if self.thread.is_alive():
            raise TimeoutError("migration communicator interruption did not finish")
        self.check()
