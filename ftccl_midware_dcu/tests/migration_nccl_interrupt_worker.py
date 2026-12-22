# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""HCU-only probe: peer SIGKILL during an active collective, survivor stays alive."""
import os
from pathlib import Path
import sys
import time
from datetime import timedelta

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from ftccl_megatron_patch import migration
from ftccl_megatron_patch.migration_fault import FaultWatcher

root = Path(sys.argv[1])
rank = int(os.environ["RANK"])
dist.init_process_group("nccl", timeout=timedelta(seconds=90))
groups = [None] + [dist.new_group([0, 1], backend="nccl") for _ in range(int(sys.argv[2]) - 1)]
values = [torch.ones(1024, device="cuda") for _ in groups]
for group, value in zip(groups, values):
    dist.all_reduce(value, group=group)
torch.cuda.synchronize()
before = (migration.Placement(0, "localhost", 0), migration.Placement(1, "localhost", 1))
plan = migration.MigrationPlan(1, 1, before, (before[0], migration.Placement(1, "localhost", 2, 1)), (1,))
if rank == 1:
    migration.write_json(root / "victim-ready.json", {"pid": os.getpid()})
    time.sleep(90)
else:
    watcher = FaultWatcher(root, plan, rank)
    watcher.start()
    migration.write_json(root / "collective-entered.json", {"pid": os.getpid()})
    try:
        pending = [dist.all_reduce(value, group=group, async_op=True)
                   for group, value in zip(groups, values)]
        for work in pending:
            work.wait()
        torch.cuda.synchronize()
    except RuntimeError as exc:
        print("COLLECTIVE_INTERRUPTED", repr(exc), flush=True)
    watcher.close()
    assert watcher.detected.is_set(), "collective returned without confirmed fault"
    migration.write_json(root / "survived.json", {"pid": os.getpid()})
    print("SURVIVOR_ALIVE", os.getpid(), flush=True)
