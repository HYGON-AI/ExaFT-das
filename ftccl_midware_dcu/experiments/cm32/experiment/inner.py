# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Route commands to this experiment's private Slurm only."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

env = os.environ
root = Path(env["NK_ROOT"])
prefix = Path(env["NK_INSTALL"])
cluster = env["NK_CLUSTER"]
A, B, C, CTL = [env["NK_" + x] for x in ("A", "B", "C", "CTL")]

TRAIN = env["NK_TRAIN"].split(",")
HEALTHY = TRAIN[:-1]
ALL = TRAIN + ([C] if env["WS_CASE"] in ("cold","warm") else [])


def field(line, key):
    match = re.search(r"(?:^|\s)" + key + r"=([^\s]+)", line)
    return match[1] if match else ""


def guard():
    conf = root / "slurm.conf"
    placement = dict(row.split() for row in (root/"placement.tsv").read_text().splitlines())
    if (env["NK_OUTER"] not in placement.values() or env["SLURM_CONF"] != str(conf)
            or root.resolve().parent != Path(env["FT_RUN"]) or root.is_symlink()
            or placement[A] != env["NK_CTL_JOB"] or any(host not in placement for host in ALL)
            or not cluster.startswith("ftcm" + env["FT_SCOPE"]) or CTL != A or len(set(ALL)) != len(ALL) or len(TRAIN) != 32
            or TRAIN[0] != A or TRAIN[-1] != B or not cluster.endswith(root.name.replace("-", ""))):
        raise RuntimeError("private Slurm scope mismatch")
    config = conf.read_text().splitlines()
    if (f"PluginDir={prefix}/lib/slurm" not in config or f"ClusterName={cluster}" not in config or f"SlurmctldPort={int(env['NK_PORT'])+1}" not in config
            or not any(x.startswith(f"SlurmctldHost={CTL}(") for x in config)
            or set(field(s, "NodeName") for s in config if s.startswith("NodeName=")) != set(ALL)):
        raise RuntimeError("refusing non-experiment Slurm configuration")
    for tool in ("scontrol", "squeue", "srun", "salloc", "sbatch", "scancel"):
        if shutil.which(tool) != str(prefix / "bin" / tool):
            raise RuntimeError(f"unexpected {tool} in PATH")


def cmd(name, *args, timeout=12, check=True):
    guard()
    options = env.copy()
    if name == "salloc":
        for key in list(options):
            if key.startswith(("SLURM_", "SALLOC_", "SBATCH_", "SRUN_")) and key != "SLURM_CONF":
                options.pop(key)
    p = subprocess.run([str(prefix/"bin"/name),*args],env=options,text=True,
                       stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=timeout)
    if check and p.returncode:
        raise RuntimeError(f"{name} {args}: {p.returncode} {p.stdout}")
    return p.stdout.strip()


def verify_controller():
    info = cmd("scontrol", "show", "config")
    if not re.search(r"(?m)^ClusterName\s*=\s*" + re.escape(cluster) + r"\s*$", info):
        raise RuntimeError("unexpected live controller")


def log(name, event, **kw):
    with (root / name).open("a") as f:
        f.write(json.dumps(dict(event=event, ns=time.time_ns(), **kw)) + "\n")


def wait_until(test, timeout, name):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if test():
            return
        if (root / "stop").stat().st_size:
            break
        time.sleep(.2)
    raise TimeoutError(name)


def job_info(job):
    return cmd("scontrol", "-o", "show", "job", job)


def node_info(host):
    return cmd("scontrol", "-o", "show", "node", host)


def require_job(job, name, hosts):
    current = job_info(job)
    if (field(current,"JobState") != "RUNNING" or field(current,"JobName") != name
            or field(current,"JobId") != job or job == env["NK_OUTER"]
            or set(cmd("scontrol", "show", "hostnames", field(current,"NodeList")).split()) != set(hosts)):
        raise RuntimeError("unexpected allocation " + current)
    return current
