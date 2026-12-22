# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Select candidate hosts using scheduler records only. No node connections or job steps."""
import concurrent.futures
import datetime
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys

BASE = Path(os.environ.get("FT_RUN", "."))


def query(*cmd):
    return sp.check_output(cmd, universal_newlines=True, timeout=110).strip()


def scan(job):
    nodes = set(query("scontrol", "show", "hostnames", job[2]).split())
    busy = set()
    # With StepMgr enabled, squeue -s alone can omit live Steps.
    for line in query("scontrol", "show", "step", job[0], "-o").splitlines():
        fields = dict(x.split("=",1) for x in line.split() if "=" in x)
        sid = fields.get("StepId","")
        if sid.endswith((".batch",".extern")):
            continue
        if not sid.startswith(job[0]+".") or "NodeList" not in fields:
            raise ValueError("unrecognized Step for job " + job[0])
        busy.update(query("scontrol", "show", "hostnames", fields["NodeList"]).split())
    return dict(job=job[0], name=job[3], left=job[1], total=len(nodes), free=sorted(nodes-busy))


def combine(reports, states, reserved):
    owners = {}
    for report in reports:
        for n in report["free"]:
            if n not in reserved and states.get(n) in ("alloc", "mix"):
                owners.setdefault(n, report["job"])
    idle = sorted(n for n, status in states.items() if status == "idle" and n not in reserved)
    count = len(set(owners).union(idle))
    return dict(jobs=reports, allocated_free=len(owners), owners=owners, idle=idle, total=count,
                eligible=count > 32, need=max(0, 33-len(owners)) if count > 32 else 0)


def inventory(job_ids=()):
    if any(not j.isdecimal() for j in job_ids):
        raise ValueError("expected numeric outer job IDs")
    if os.environ.get("SLURM_CONF") or not job_ids:
        raise RuntimeError("requires an explicit outer allocation")
    rows = query("squeue","-h","-p",os.environ["FT_PARTITION"],"-u",query("id", "-un"),"-t","RUNNING","-o","%i|%L|%N|%j")
    jobs = [[s.strip() for s in line.split("|",3)] for line in rows.splitlines()]
    if job_ids:
        jobs = [job for job in jobs if job[0] in job_ids]
        if {job[0] for job in jobs} != set(job_ids):
            raise RuntimeError("requested allocation is not running for this user in the configured partition")
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        reports = list(pool.map(scan, jobs))
    states = {}
    for row in query("sinfo","-N","-h","-p",os.environ["FT_PARTITION"],"-o","%N|%t|%G").splitlines():
        n, st, gres = map(str.strip, row.split("|"))
        if re.fullmatch(re.escape(os.environ["FT_GRES"]) + r"(?:\(.*\))?", gres):
            states[n] = st
    data = combine(reports, states, set())
    data["time"] = datetime.datetime.now().astimezone().isoformat()
    with (BASE / "capacity.jsonl").open("a") as out:
        out.write(json.dumps(data) + "\n")
    return data


def placement(owners, preferred):
    # Preserve old slots before filling holes so rank 206 stays on the same device when possible.
    if len(owners) < 33 or len(preferred) != 33 or len(set(preferred)) != 33:
        raise ValueError("need 33 distinct assigned hosts")
    replacements = iter(sorted(set(owners)-set(preferred)))
    return [(n,owners[n]) for n in [h if h in owners else next(replacements) for h in preferred]]


if __name__ == "__main__":
    print(json.dumps(inventory(sys.argv[1:]), ensure_ascii=False, indent=2))
