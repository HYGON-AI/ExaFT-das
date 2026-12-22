# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Compare like-for-like updates. Never replace the original step 9 with its replay."""
from collections import Counter
import json
import math
from pathlib import Path
import sys

STATE = ("model", "optimizer", "rng", "scheduler", "samples")


def records(case, rank, generation, strict):
    folder = f"g0-r{rank}" if not generation else (
        f"rejoin1-r{rank}" if rank < 248 else f"g1-r{rank}")
    path = case / "train" / folder / "audit.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    cfg, = [x for x in rows if x["event"] == "config"]
    if strict:
        from cleanup import CASES
        hosts = (case/"allowed.hosts").read_text().split()
        host = hosts[32 if generation and rank >= 248 else rank//8]
        start = rank//128*128 + rank%4
        if ((cfg["rank"],cfg["generation"],cfg["host"],cfg["device"]) != (rank,generation,host,rank%8)
                or cfg["flags"] != [False,CASES[case.name],True]
                or cfg["dp"] != list(range(start,start+128,4))
                or not any("libftccl" in lib for lib in cfg["libraries"])
                or not any("librccl.so" in lib for lib in cfg["libraries"])):
            raise ValueError(f"Unexpected placement or configuration in {path}")
    data = {}
    for row in rows:
        event = row["event"]
        if event not in ("initial","save","load","update","dp_trace","reduce","raw_saved"):
            continue
        key = (row["step"], event)
        if key in data:
            raise ValueError(f"Duplicate {key} in {path}")
        data[key] = row
    end = 20 if generation or case.name.startswith("healthy") else 9
    events = [json.loads(s) for s in (path.parent/"events.jsonl").read_text().splitlines()]
    expected = list(range(12 if generation else 4,end+1,4))
    submitted = [e for e in events if e["event"]=="SUBMITTED"]
    committed = [e for e in events if e["event"]=="COMMITTED"]
    if ([e["step"] for e in submitted] != expected or [e["step"] for e in committed] != expected
            or any(not e["queue_cpu_shm"] or not e["worker_cpu_shm"] for e in submitted)
            or any(e["generation"]!=generation or e["world"]!=256 for e in committed)
            or [e["step"] for e in events if e["event"]=="RESTORED"] != ([8] if generation else [])):
        raise ValueError(f"Incomplete CPU SHM save or restore record in {folder}")
    result = {}
    for step in range(9 if generation else 1, end+1):
        update = data[step,"update"]
        loss = update["loss"]
        if (update["skipped"] or update["samples"] != step*64
                or rank >= 128 and (loss is None or not math.isfinite(loss))):
            raise ValueError(f"Invalid update {step} in {path}")
        fields = {"samples":update["samples"]}
        if loss is not None:
            fields["loss"] = loss
        reduction = data[step,"reduce"]
        buckets = reduction["buckets"]
        exact = reduction.get("exact", [])
        if not buckets or (strict and step in (1,9) and len(exact) != len(buckets)):
            raise ValueError(f"Missing reduction data {step} in {path}")
        if strict and 206 in cfg["dp"] and step in (1,9):
            if data[step,"raw_saved"]["directory"] != f"g{generation}-s{step}-r{rank}":
                raise ValueError(f"Wrong raw trace {step} in {path}")
        for i,(n,x,y) in enumerate(buckets):
            fields[f"pre/{i}"] = [n,x]
            fields[f"post/{i}"] = [n,y]
            if exact:
                before,after = exact[i]
                fields[f"pre_exact/{i}"] = before
                fields[f"post_exact/{i}"] = after
        trace = data[step,"dp_trace"]["fields"]
        if not {"param","grad","exp_avg","exp_avg_sq"} <= {k.split("/")[-1] for k,n,d in trace}:
            raise ValueError(f"Incomplete optimizer data {step} in {path}")
        for k,n,d in trace:
            fields[k.split("/")[-1]+"/"+k] = [n,d]
        result[step] = fields
    snapshots = {}
    for step in ([8,12,16,20] if generation else range(0,end+1,4)):
        event = "load" if generation and step == 8 else "save" if step else "initial"
        row = data[step,event]
        snapshots[step] = {k:row[k] for k in STATE}
    return cfg["flags"],result,snapshots


def analyze(case, other=None, strict=True):
    counts, changes = Counter(), []
    def compare(rank, step, a, b):
        if a.keys() != b.keys():
            raise ValueError(f"Different field sets rank={rank} step={step}")
        for key, left in a.items():
            counts[key.split("/")[0]] += 1
            if left != b[key]:
                changes.append(dict(rank=rank, step=step, field=key, left=left, right=b[key]))
    def read(c,r):
        phases = [records(c,r,0,strict)]
        if not c.name.startswith("healthy"):
            phases.append(records(c,r,1,strict))
        return phases
    for rank in range(256):
        aa = read(case,rank)
        if other is None:
            if len(aa)==1:
                continue
            (f,x,u),(g,y,v) = aa
            if f != g:
                raise ValueError("Reduction flags changed on restart")
            compare(rank,8,u[8],v[8])
            compare(rank,9,x[9],y[9])
        else:
            bb = read(other,rank)
            if any(t[0]!=aa[0][0] for t in aa+bb):
                raise ValueError("Cross-flag comparison is not a recovery check")
            for step in range(21):
                # For interrupted training the valid trajectory uses the replay from step 9.
                a,b = (phases[-1 if step>=9 else 0] for phases in (aa,bb))
                if step:
                    compare(rank,step,a[1][step],b[1][step])
                if step%4==0:
                    compare(rank,step,a[2][step],b[2][step])
    return dict(left=case.name,right=other.name if other else "replay",counts=dict(counts),
                result="DIFF" if changes else "MATCH" if counts else "RECORDED",differences=changes)


if __name__ == "__main__":
    print(json.dumps(analyze(*map(Path,sys.argv[1:])),indent=2))
