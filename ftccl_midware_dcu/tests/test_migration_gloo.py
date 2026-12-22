# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Real process death + replacement, fixed world and exact training comparison."""
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from ftccl_megatron_patch import migration


def free_port():
    # Reserve both generation ports before selecting a test rendezvous.
    for _ in range(100):
        with socket.socket() as first, socket.socket() as second:
            first.bind(("127.0.0.1", 0))
            port = first.getsockname()[1]
            if port > 65533:
                continue
            try:
                second.bind(("127.0.0.1", port + 2))
            except OSError:
                continue
            return port
    raise RuntimeError("no free test rendezvous ports")


@pytest.mark.parametrize("fault_mode", [False, True])
def test_sigkill_replacement_matches_uninterrupted_training(tmp_path, fault_mode):
    pytest.importorskip("torch")
    before = tuple(migration.Placement(r, "localhost", r) for r in range(2))
    p = migration.MigrationPlan(1, 3, before, (before[0], migration.Placement(1, "localhost", 2, 1)), (1,))
    processes, logs = [], []

    def launch(root, rank, port, generation=0, control=False):
        env = os.environ.copy()
        env.update(RANK=str(rank), MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port),
                   FTCCL_MIGRATION_DIR=str(root), FTCCL_MIGRATION_GENERATION=str(generation),
                   FTCCL_MIGRATION_TIMEOUT="40", OMP_NUM_THREADS="1", PYTHONPATH="",
                   FTCCL_PATCH_ENABLE="0", MIGRATION_CONTROL="1" if control else "0")
        env["FTCCL_MIGRATION_FAULT_MODE"] = "1" if fault_mode and not control else "0"
        log = (root / f"test.{rank}.{generation}.log").open("wb")
        logs.append(log)
        proc = subprocess.Popen([sys.executable, str(Path(__file__).with_name("migration_gloo_worker.py"))],
                                env=env, stdout=log, stderr=subprocess.STDOUT)
        processes.append(proc)
        return proc

    def wait(root, names, alive):
        deadline = time.monotonic() + 45
        while not all((root / name).exists() for name in names):
            if any(proc.poll() is not None for proc in alive):
                pytest.fail("worker exited early: " + "\n".join(path.read_text() for path in root.glob("test.*.log")))
            if time.monotonic() >= deadline:
                pytest.fail("worker timed out: " + "\n".join(path.read_text() for path in root.glob("test.*.log")))
            time.sleep(0.05)

    try:
        golden = tmp_path / "golden"
        golden.mkdir()
        port = free_port()
        control = [launch(golden, r, port, control=True) for r in range(2)]
        for proc in control:
            assert proc.wait(timeout=45) == 0, "\n".join(path.read_text() for path in golden.glob("test.*.log"))
        root = tmp_path / "migration"
        root.mkdir()
        migration.write_json(root / "plan.json", p.to_dict())
        port = free_port()
        survivors = launch(root, 0, port)
        victim = launch(root, 1, port)
        wait(root, ["snapshot.0.json", "snapshot.1.json"], (survivors, victim))
        snapshot = migration.commit_snapshot(root, p)
        survivor_pid = survivors.pid
        if fault_mode:
            wait(root, ["armed.0.json", "armed.1.json"], (survivors, victim))
            deadline = time.monotonic() + 10
            while migration.read_json(root / "step.1.json")["iteration"] < 4:
                assert time.monotonic() < deadline
                time.sleep(0.01)
        victim.kill()
        assert victim.wait(timeout=10) == -signal.SIGKILL
        if fault_mode:
            from test_migration import load_launcher
            migration.write_json(root / "exit.1.0.json", {"status": -signal.SIGKILL})
            load_launcher().wait_for_fault(root, p, {(0, 0): survivors, (1, 0): victim}, 10)
        migration.write_json(root / "activate.json", {"generation": 1, "iteration": 3})
        replacement = launch(root, 1, port, generation=1)
        wait(root, ["complete.0.json", "complete.1.json"], (survivors, replacement))
        for proc in (survivors, replacement):
            assert proc.wait(timeout=45) == 0
        assert migration.read_json(root / "complete.0.json")["pid"] == survivor_pid
        assert migration.read_json(root / "complete.1.json")["pid"] == replacement.pid != victim.pid
        assert all(migration.read_json(root / f"complete.{r}.json")["iteration"] == 6 for r in range(2))
        for rank in range(2):
            restored = migration.read_json(root / f"restored.{rank}.json")
            assert restored["digest"] == snapshot["ranks"][rank]["digest"]
            actual = migration.read_json(root / f"values.{rank}.json")
            expected = migration.read_json(golden / f"values.{rank}.json")
            assert actual["digest"] == expected["digest"]
            assert actual["losses"] == expected["losses"][3:]
            assert migration.read_json(root / f"progress.{rank}.json")["iteration"] == 6
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=10)
        for log in logs:
            log.close()
