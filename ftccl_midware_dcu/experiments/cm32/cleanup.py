# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Run after the launcher has joined every outer Step. Delete only this case's checkpoints."""
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(os.environ.get("FT_RUN", Path(__file__).resolve().parent))
SHARE = Path(os.environ.get("FT_DATA", ROOT / "data"))
CASES = {'warm-1': False, 'cold-2': False, 'healthy-3': False, 'warm-4': True, 'cold-5': True, 'healthy-6': True}


def read(path):
    return json.loads(path.read_text())


def reclaim(case, cp):
    if case.is_symlink() or cp.is_symlink() or cp.resolve() != cp or case.resolve() != case:
        raise ValueError("unexpected link")
    if not (case/"workers.exited").is_file():
        raise RuntimeError("outer workers have not exited")
    hosts = (case/"allowed.hosts").read_text().split()
    if len(set(hosts)) != (32 if case.name.startswith("healthy") else 33):
        raise RuntimeError("bad host inventory")
    activity = {}
    for host in hosts:
        finished = read(case/f"cleanup-{host}.json")
        if finished["containers"] is not None or finished["slurmd"] not in (0, -15, None):
            raise RuntimeError("unverified release on " + host)
        if finished["kfd"] or len(finished["vram"]) != 8 or max(finished["vram"]) >= 64*1024**2:
            activity[host] = finished
    identity = (case/"checkpoint.identity").read_text().split()
    stat = cp.stat()
    # Device numbers of the shared mount can differ on the two machines.
    if (len(identity) != 3 or identity[1:] != [str(stat.st_ino),str(os.getuid())]
            or stat.st_uid != os.getuid() or not cp.is_dir() or cp.name != "ckpt-"+case.name):
        raise RuntimeError("checkpoint ownership/identity mismatch")
    tracker = cp/"latest_checkpointed_iteration.txt"
    if tracker.is_file():
        shutil.copyfile(tracker,case/"tracker.txt")
    with (case/"inventory.txt").open("w") as inventory:
        for path in sorted(cp.rglob("*")):
            if path.is_symlink():
                raise RuntimeError("unexpected checkpoint symlink")
            if path.is_file():
                inventory.write(f"train/checkpoints/{path.relative_to(cp)} {path.stat().st_size}\n")
    for config in sorted(cp.glob("iter_*/run_config.yaml"), reverse=True):
        shutil.copyfile(config, case/"config-effective.yaml")
        break
    shutil.rmtree(cp)
    if cp.exists():
        raise RuntimeError("checkpoint cleanup incomplete")
    note = dict(removed=True, path=str(cp), ns=time.time_ns(), device_activity=activity)
    (case/"reclaimed.json").write_text(json.dumps(note))
    return note


def receipts(case, trace):
    recovery = not case.name.startswith("healthy")
    hosts = (case/"allowed.hosts").read_text().split()
    snapshots = [(0,1),(0,9)] + ([(1,9)] if recovery else [])
    summary = []
    for gen, step in snapshots:
        for rank in range(130,256,4):
            folder = trace/f"g{gen}-s{step}-r{rank}"
            m = read(folder/"manifest.json")
            flags = [False,CASES[case.name],True]
            host = hosts[32 if gen and rank>=248 else rank//8]
            if (m["rank"],m["step"],m["generation"],m["flags"],m["host"],m["device"]) != (
                    rank,step,gen,flags,host,rank%8):
                raise ValueError("wrong trace location " + str(folder))
            if m["bytes"] != (folder/"data.pt").stat().st_size:
                raise ValueError("short write " + str(folder))
            keys = set(m["tensors"])
            if not {"reduce/0/local_input","reduce/0/output"} <= keys:
                raise ValueError("missing collective trace " + str(folder))
            if m["dp"] != list(range(130,256,4)):
                raise ValueError("wrong DP group " + str(folder))
            for dest in (222,242):
                if rank not in (206,dest) and f"reduce/0/to_r{dest}" not in keys:
                    raise ValueError("missing reduction operand " + str(folder))
            for suffix in ("/before/param","/before/grad","/after/param","/after/exp_avg","/after/exp_avg_sq"):
                if not any(k.startswith("adam/") and k.endswith(suffix) for k in keys):
                    raise ValueError("missing Adam field " + str(folder) + suffix)
            ops = [e for e in m["events"] if "op" in e]
            if rank == 206:
                if "reduce/0/full_input" not in keys or not ops:
                    raise ValueError("missing source bucket or operator records " + str(folder))
                for op in ops:
                    if not all(op["key"]+"/"+key in keys for key in ("x","dy","output")):
                        raise ValueError("missing operand " + op["key"])
                for param in ("output_layer.weight","layers.1.mlp.linear_fc1.weight","layers.4.mlp.linear_fc1.weight"):
                    if sum(param+"/" in op["key"] for op in ops) < 2:
                        raise ValueError("missing microbatch " + str(folder) + " " + param)
            summary.append(dict(folder=folder.name, tensors=len(keys), bytes=m["bytes"], ops=len(ops),
                                indices=sum(e["solution_index"] is not None for e in ops)))
    (case/"receipts.json").write_text(json.dumps(summary,indent=2))


def main(name):
    if (Path(__file__).resolve().parent != Path(os.environ["FT_HOME"]) or name not in CASES
            or ROOT != Path(os.environ["FT_RUN"]).resolve() or ROOT/name != Path(os.environ["NK_ROOT"])
            or SHARE != Path(os.environ["FT_DATA"]).resolve()
            or SHARE/("ckpt-"+name) != Path(os.environ["NK_CHECKPOINT"])):
        raise ValueError("unrecognized experiment")
    case, cp = ROOT/name, SHARE/("ckpt-"+name)
    host, job = (case/"placement.tsv").read_text().splitlines()[0].split()
    if os.environ["SLURM_JOB_ID"] != job or os.uname().nodename.split(".")[0] != host:
        raise RuntimeError("must run in the assigned controller CPU step")
    if cp.exists():
        note = reclaim(case,cp)
        print("checkpoint removed",note["path"],flush=True)
    else:
        note = read(case/"reclaimed.json")
    if note["device_activity"] or not note["removed"]:
        raise RuntimeError("inspect residual device owners before continuing")
    if (read(case/"cleanup-controller.json")["slurmctld"] != 0 or
            any(read(case/"released.json")[k] for k in ("jobs","steps"))):
        raise RuntimeError("private scheduler cleanup incomplete")
    if "JobState=COMPLETED" not in read(case/"final.json")["snapshot"]:
        raise RuntimeError("training interrupted, evidence retained")
    if int((case/"tracker.txt").read_text()) != 20:
        raise RuntimeError("training finished without final tracker")
    receipts(case, SHARE/("trace-"+name))
    from precision import analyze
    result = analyze(case)
    (case/"precision.json").write_text(json.dumps(result,indent=2))
    scores = {"replay":result["result"]}
    for previous, flag in CASES.items():
        if previous == name:
            break
        if flag == CASES[name] and (ROOT/previous/"complete.json").is_file():
            pair = analyze(ROOT/previous,case)
            (case/("vs-"+previous+".json")).write_text(json.dumps(pair,indent=2))
            scores[previous] = pair["result"]
    (case/"complete.json").write_text(json.dumps(dict(name=name,accum=CASES[name],removed=True,precision=scores)))
    print(name,"complete",flush=True)


if __name__=="__main__":
    main(sys.argv[1])
