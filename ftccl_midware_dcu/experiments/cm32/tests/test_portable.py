# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Check the relocated scheduler config and cleanup boundary without launching a job."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

home = Path(os.environ["FT_HOME"])
prefix = home/"runtime/slurm"
hosts = [f"host{n:02d}" for n in range(33)]
for file in ("start.sh", "experiment/launch.sh"):
    assert (home/file).is_file()
for opts in (["warm", "123"], ["matrix", "123"], ["cold", "--inject"], ["healthy", "x"]):
    assert subprocess.run(["bash",str(home/"start.sh"),*opts],stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode == 2
with TemporaryDirectory() as tmp:
    suite = Path(tmp).resolve()
    root = suite/"warm-4"
    root.mkdir()
    (root/"placement.tsv").write_text("".join(f"{h}\t101\n" for h in hosts))
    for i,h in enumerate(hosts):
        (root/(h+".json")).write_text(json.dumps(dict(host=h, ip=f"192.0.2.{i+1}", hardware="CPUs=128 RealMemory=512000")))
    os.environ.update(FT_RUN=str(suite), FT_DATA=str(suite), FT_SCOPE="a1b2", NK_ROOT=str(root),
        NK_CLUSTER="ftcma1b2warm4", NK_PORT="24100", NK_FIRST="971401", NK_OUTER="101", NK_CTL_JOB="101",
        NK_A=hosts[0], NK_B=hosts[31], NK_C=hosts[-1], NK_CTL=hosts[0], WS_CASE="warm",
        NK_TRAIN=",".join(hosts[:32]), NK_KIT=str(home/"experiment"), SLURM_JOB_ID="101", SLURM_STEP_ID="1",
        SLURM_CONF=str(root/"slurm.conf"), PATH=str(prefix/"bin")+":"+os.environ["PATH"])
    import cluster,inner
    cluster.write_config("192.0.2.1")
    inner.guard()
    conf=Path(os.environ["SLURM_CONF"])
    saved=conf.read_text()
    assert saved.count("NodeName=")==33 and f"PluginDir={prefix}/lib/slurm" in saved
    assert "SchedulerParameters=permit_job_expansion" in saved
    for broken in (saved.replace("ClusterName=ftcm","ClusterName=other"), saved.replace("NodeName=host01","NodeName=alien")):
        conf.write_text(broken)
        try:
            inner.guard()
        except RuntimeError:
            pass
        else:
            raise AssertionError("accepted unrelated scheduler or host")
    conf.write_text(saved)
    from cleanup import reclaim
    cp=suite/"ckpt-warm-4"
    cp.mkdir()
    (root/"allowed.hosts").write_text("\n".join(hosts))
    (root/"workers.exited").touch()
    for h in hosts:
        (root/f"cleanup-{h}.json").write_text(json.dumps(dict(containers=None,slurmd=0,kfd=0,vram=[0]*8)))
    identity=root/"checkpoint.identity"
    identity.write_text(f"0 0 {os.getuid()}")
    (cp/"latest_checkpointed_iteration.txt").write_text("20")
    try:
        reclaim(root,cp)
    except RuntimeError:
        pass
    else:
        raise AssertionError("unrelated checkpoint removed")
    assert cp.is_dir()
    identity.write_text(f"0 {cp.stat().st_ino} {os.getuid()}")
    assert reclaim(root,cp)["removed"] and not cp.exists() and (root/"tracker.txt").read_text()=="20"
print("PASS relocated private Slurm, foreign cluster/node rejection, injection opt-in and checkpoint identity")
