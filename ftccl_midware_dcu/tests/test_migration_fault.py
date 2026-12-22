# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
from pathlib import Path
import signal
import sys
import threading
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_megatron_migration import migration, wait_for_fault
from run_megatron_migration_demo import build_plan
from ftccl_megatron_patch.migration_fault import FaultWatcher, interrupt_communicators


def plan():
    before = tuple(migration.Placement(r, "localhost", r) for r in range(2))
    return migration.MigrationPlan(1, 3, before, (before[0], migration.Placement(1, "localhost", 2, 1)), (1,))


def test_exit_detection_does_not_require_an_injection_request(tmp_path):
    alive = SimpleNamespace(poll=lambda: None)
    migration.write_json(tmp_path / "exit.1.0.json", {"status": -signal.SIGKILL})
    record = wait_for_fault(tmp_path, plan(), {(0, 0): alive, (1, 0): alive}, 1)
    assert record["source"] == "worker-exit"
    assert record["failed_ranks"] == [1]
    assert not (tmp_path / "kill.1.0.json").exists()


@pytest.mark.parametrize("rank,status", [(0, -9), (1, 0)])
def test_unplanned_or_clean_exit_is_not_recovered(tmp_path, rank, status):
    alive = SimpleNamespace(poll=lambda: None)
    migration.write_json(tmp_path / f"exit.{rank}.0.json", {"status": status})
    with pytest.raises(RuntimeError, match="unexpected worker exit"):
        wait_for_fault(tmp_path, plan(), {(0, 0): alive, (1, 0): alive}, 1)


def test_lost_worker_channel_is_not_treated_as_confirmed_death(tmp_path):
    alive = SimpleNamespace(poll=lambda: None)
    disconnected = SimpleNamespace(poll=lambda: 255)
    with pytest.raises(RuntimeError, match="without confirmed"):
        wait_for_fault(tmp_path, plan(), {(0, 0): alive, (1, 0): disconnected}, 1)


def test_watcher_interrupts_once_for_matching_generation(tmp_path):
    calls = []
    watcher = FaultWatcher(tmp_path, plan(), 0, interrupt=lambda: calls.append(1))
    watcher.start()
    migration.write_json(tmp_path / "fault.json", {"generation": 1, "iteration": 3, "failed_ranks": [1]})
    migration.wait_json(tmp_path / "interrupted.0.json", 2)
    watcher.close()
    assert calls == [1]
    assert watcher.check()


def test_all_backend_aborts_start_before_waiting(monkeypatch):
    import torch.distributed as dist
    import torch.distributed.distributed_c10d as c10d

    # Models device-wide synchronization: neither abort can finish until both start.
    barrier = threading.Barrier(2, timeout=1)
    completed = []

    class Backend:
        def abort(self):
            barrier.wait()
            completed.append(self)

        def _group_start(self):
            pass

        def _group_end(self):
            pass

    class Group:
        def __init__(self, backend):
            self.backend = backend

        def _get_backend(self, device):
            return self.backend

    backends = [Backend(), Backend()]
    monkeypatch.setattr(dist, "ProcessGroupNCCL", Backend)
    groups = {Group(backends[0]): "0", Group(backends[1]): "1", Group(backends[0]): "alias"}
    monkeypatch.setattr(c10d, "_world", SimpleNamespace(pg_names=groups))
    interrupt_communicators()
    assert set(completed) == set(backends) and len(completed) == 2
    assert c10d._world.pg_names is groups  # The main training thread still owns registry teardown.


def test_spare_placement_preserves_all_survivors(tmp_path):
    training, spare = tmp_path / "training", tmp_path / "spare"
    training.write_text("localhost slots=4\n")
    spare.write_text("localhost slots=1\n")
    args = SimpleNamespace(tp=1, pp=1, cp=1, ep=1, world_size=4, hostfile=str(training),
        spare_hostfile=str(spare), spare_device=4, failure_rank=3, master_addr="127.0.0.1",
        snapshot_iteration=3, train_iters=8)
    result = build_plan(args)
    assert result.before[:3] == result.after[:3]
    assert result.after[3].device == 4
    assert result.world_size == 4
    args.spare_device = 0
    with pytest.raises(ValueError, match="overlaps"):
        build_plan(args)
