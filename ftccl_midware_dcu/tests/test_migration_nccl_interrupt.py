# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Opt-in real HCU collective interruption test; reserves devices 0 and 1."""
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


@pytest.mark.skipif(os.environ.get("FTCCL_TEST_DCU") != "1", reason="requires two allocated DCUs")
@pytest.mark.parametrize("group_count", [1, 2])
def test_peer_death_interrupts_active_collective_without_survivor_exit(tmp_path, group_count):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    children, logs = [], []
    try:
        for rank in range(2):
            env = os.environ.copy()
            env.update(RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK="0", MASTER_ADDR="127.0.0.1",
                       MASTER_PORT=str(port), HIP_VISIBLE_DEVICES=str(rank), FTCCL_PATCH_ENABLE="0",
                       TORCH_NCCL_ASYNC_ERROR_HANDLING="0", NCCL_ASYNC_ERROR_HANDLING="0",
                       NCCL_IB_DISABLE="1", NCCL_SOCKET_IFNAME="lo", NCCL_NET_PLUGIN="none")
            for key in ("LD_PRELOAD", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
                env.pop(key, None)
            log = (tmp_path / f"rank.{rank}.log").open("xb")
            logs.append(log)
            children.append(subprocess.Popen([sys.executable,
                str(Path(__file__).with_name("migration_nccl_interrupt_worker.py")), str(tmp_path), str(group_count)],
                env=env, stdout=log, stderr=subprocess.STDOUT))
        for name in ("collective-entered.json", "victim-ready.json"):
            migration.wait_json(tmp_path / name, 45)
        time.sleep(0.2)
        assert children[0].poll() is None
        children[1].kill()
        assert children[1].wait(timeout=10) == -signal.SIGKILL
        migration.write_json(tmp_path / "fault.json", {"generation": 1, "iteration": 1, "failed_ranks": [1]})
        assert children[0].wait(timeout=45) == 0, (tmp_path / "rank.0.log").read_text()
        assert migration.read_json(tmp_path / "survived.json")["pid"] == children[0].pid
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=10)
        for log in logs:
            log.close()
