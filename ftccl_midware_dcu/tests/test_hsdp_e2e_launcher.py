# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest


@pytest.mark.parametrize("allocation,world", [("hostfile", 4), ("slurm", 6)])
def test_e2e_reuses_multinode_allocation(tmp_path, allocation, world):
    source = Path(__file__).resolve().parents[1]
    scripts = tmp_path / "ftccl_midware_dcu/scripts"
    scripts.mkdir(parents=True)
    for name in ("run_megatron_hsdp_e2e.sh", "run_megatron_hsdp_multinode.sh",
                 "run_megatron_hsdp_real_kill_demo.py"):
        shutil.copyfile(source / "scripts" / name, scripts / name)
        (scripts / name).chmod(0o755)
    (tmp_path / "env.sh").write_text('export FTCCL_TEST_ENV_LOADED=1\n')
    binaries = tmp_path / "bin"
    binaries.mkdir()
    scontrol = binaries / "scontrol"
    scontrol.write_text("#!/bin/sh\nprintf 'node-a\\nnode-b\\nnode-c\\n'\n")
    scontrol.chmod(0o755)
    python = binaries / "python3"
    capture = "import json,os,sys; json.dump({'args':sys.argv[1:],'env':os.environ['FTCCL_TEST_ENV_LOADED']},open(os.environ['TEST_INVOCATION'],'w'))"
    python.write_text(f'#!/bin/sh\nif [ "$1" = "-" ]; then exec {shlex.quote(sys.executable)} "$@"; fi\n'
                      f'exec {shlex.quote(sys.executable)} -c {shlex.quote(capture)} "$@"\n')
    python.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("FTCCL_", "FTCCl_", "SLURM_"))}
    env.update(PATH=f"{binaries}:{env['PATH']}", FTCCL_ROOT=str(tmp_path),
               FTCCL_RCCL_HOME=str(tmp_path), FTCCL_SLOTS_PER_NODE="2",
               TEST_INVOCATION=str(tmp_path / "invocation.json"))
    if allocation == "hostfile":
        hostfile = tmp_path / "hosts"
        hostfile.write_text("# allocation\nnode-a slots=2\n\nnode-b slots=2\n")
        env["FTCCL_HOSTFILE"] = str(hostfile)
    else:
        env.update(SLURM_JOB_ID="test", SLURM_JOB_NODELIST="test-nodes")
    subprocess.run(["bash", str(scripts / "run_megatron_hsdp_e2e.sh"),
                    "--mode", "real-kill", "--inner", "2"], env=env, check=True)
    result = json.loads((tmp_path / "invocation.json").read_text())
    args = result["args"]
    assert result["env"] == "1"
    assert args[0].endswith("run_megatron_hsdp_real_kill_demo.py")
    assert args[args.index("--world-size") + 1] == str(world)
    assert args[args.index("--num-distributed-optimizer-instances") + 1] == str(world // 2)
    assert args[args.index("--master-addr") + 1] == "node-a"
    assert args[args.index("--recovery-strategy") + 1] == "bypass"
    assert "--spare-hostfile" not in args
