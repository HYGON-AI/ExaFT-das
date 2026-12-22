# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Submit the pending CM cases using free nodes inside the selected live allocations."""
import fcntl
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time

from capacity import inventory
from cleanup import ROOT, SHARE, CASES, read



def notify(*message):
    print(time.strftime("%F %T"),*message,flush=True)


def select_nodes(owners, preferred, mode, priority):
    required = 32 if mode == "healthy" else 33
    if len(owners) < required:
        return []
    if len(preferred) >= required and all(h in owners for h in preferred[:required]):
        return preferred[:required]
    ordered = sorted(owners, key=lambda h: (owners[h] not in priority, h))
    if preferred:
        # Keep previous rank placement whenever possible. Slurm runs the batch on the first host.
        ordered = [h for h in preferred if h in owners] + [h for h in ordered if h not in preferred]
    return sorted(ordered[:required])


def run(jobs):
    if Path.cwd() != ROOT or os.getenv("SLURM_CONF") or os.getenv("SLURM_JOB_ID"):
        raise RuntimeError("Use the outer login shell")
    with open("matrix.lock","a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        Path("matrix.pid").write_text(str(os.getpid()))
        mapping = ROOT/"placement.tsv"
        for name, flag in CASES.items():
            if os.environ["FT_MODE"] != "matrix" and (name.split("-")[0] != os.environ["FT_MODE"]
                    or str(flag).lower() != os.environ["FT_ACCUM"]):
                continue
            mode, number = name.split("-")
            path = ROOT/name
            if (path/"complete.json").exists():
                done = read(path/"complete.json")
                if (done["name"] != name or done["accum"] != flag or not done["removed"]
                        or not (path/"precision.json").exists() or (SHARE/("ckpt-"+name)).exists()):
                    raise RuntimeError("Incomplete checkpoint cleanup")
                continue
            if (path.exists() or (ROOT/(name+".log")).exists() or (SHARE/("trace-"+name)).exists()
                    or (SHARE/("ckpt-"+name)).exists()):
                raise RuntimeError("Review previous attempt: " + name)
            if Path("STOP").exists():
                notify("STOP")
                return
            report = inventory(jobs)
            owners = report["owners"]
            priority = {r["job"] for r in report["jobs"] if r["name"] in ("test","test2")}
            exclusion = Path("exclude.hosts")
            if exclusion.exists():
                for h in exclusion.read_text().split():
                    owners.pop(h,None)
            required = 32 if mode == "healthy" else 33
            if len(owners) < required:
                notify("INSUFFICIENT",name,"job upper bound",len(owners),"partition idle",len(report["idle"]))
                return 75
            # Each reserved host checks all devices again inside its outer Step.
            preferred = [line.split()[0] for line in mapping.read_text().splitlines()] if mapping.exists() else []
            if len(set(preferred)) != len(preferred):
                raise RuntimeError("Duplicate nodes in placement.tsv")
            hosts = select_nodes(owners,preferred,mode,priority)
            count = {r['job']:list(owners.values()).count(r['job']) for r in report['jobs']}
            if not hosts:
                notify("INSUFFICIENT",name,count,"partition idle",len(report["idle"]),"shortfall",required-len(owners))
                return 75
            if shutil.disk_usage(SHARE).free < 370*1024**3:
                raise RuntimeError("Insufficient storage for a full checkpoint and traces")
            mapping.write_text("".join(f"{h}\t{owners[h]}\n" for h in hosts))
            notify("START",name,flag,count,hosts)
            with (ROOT/(name+".log")).open("x") as log:
                rc=sp.call(["bash",str(Path(__file__).resolve().parent/"experiment/launch.sh"),mode,number,str(flag).lower()],stdout=log,stderr=sp.STDOUT)
            if rc or not (path/"complete.json").exists():
                raise RuntimeError(f"{name} rc={rc}, see launch and cleanup logs")
            notify("COMPLETE",name,read(path/"complete.json"))
        notify("SELECTED_CASES_COMPLETE")


if __name__ == "__main__":
    sys.exit(run(sys.argv[1:]))
