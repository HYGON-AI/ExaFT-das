# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Compare retained tensors after the round, including BF16 bits, in CPU-only chunks."""
import hashlib
import json
from pathlib import Path
import sys

import torch
from experiment.capture import bits
from cleanup import SHARE, read


def differences(a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        return dict(kind="layout", left=str((a.dtype,a.shape)), right=str((b.dtype,b.shape)))
    a,b = a.view(-1),b.view(-1)
    width = a.element_size()
    count, maximum, sample = 0, 0, {}
    for start in range(0, a.numel(), 1024*1024):
        x,y = a[start:start+1024*1024],b[start:start+1024*1024]
        mask = (x.view(torch.uint8)!=y.view(torch.uint8)).view(-1,width).any(dim=1)
        n = int(mask.sum())
        if not n:
            continue
        if not count:
            pos = int(mask.nonzero()[0,0])
            sample = dict(first_index=start+pos, left=x[pos].item(), right=y[pos].item(),
                          left_bits=bytes(bits(x[pos])).hex(),right_bits=bytes(bits(y[pos])).hex())
        maximum = max(maximum, float((x[mask].double()-y[mask].double()).abs().max()))
        count += n
    return dict(count=count, max_abs=maximum, **sample)


def compare(a, b):
    m, n = (read(path/"manifest.json") for path in (a,b))
    if (m["rank"],m["step"],m["flags"]) != (n["rank"],n["step"],n["flags"]):
        raise ValueError("unaligned records")
    left, right = m["tensors"], n["tensors"]
    changed = [k for k in left if k in right and left[k] != right[k]]
    first = {e["key"]:e for e in m["events"] if "op" in e}
    other = {e["key"]:e for e in n["events"] if "op" in e}
    yield dict(kind="summary", rank=m["rank"], step=m["step"], tensors=len(left),
               hosts=[m["host"],n["host"]], missing=sorted(left.keys()^right.keys()),
               changed=len(changed), ops_changed=[k for k in first if first[k]!=other.get(k)],
               missing_indices=[sum(e["solution_index"] is None for e in call.values())
                                for call in (first,other)])
    if not changed:
        return
    x,y = [torch.load(path/"data.pt",map_location="cpu",weights_only=True,mmap=True) for path in (a,b)]
    for key in changed:
        for data, meta in ((x,left),(y,right)):
            if hashlib.sha256(bits(data[key])).hexdigest()!=meta[key]["sha256"]:
                raise ValueError(f"stored bytes do not match manifest {key}")
        delta = differences(x[key],y[key])
        if key.endswith("/full_input") and "first_index" in delta:
            idx = delta["first_index"]
            spans = next(e["offsets"] for e in m["events"] if e["key"]==key.rsplit("/",1)[0] and "offsets" in e)
            delta["parameter"] = next(([p,idx-start] for p,(start,length) in spans.items()
                                       if start<=idx<start+length),None)
        yield dict(rank=m["rank"],tensor=key,step=m["step"],**delta)


def round_diff(names, out):
    available = list(names)
    pairs = [(n,0,n,1,9) for n in available if not n.startswith("healthy")]
    for i,a in enumerate(available):
        for b in available[i+1:]:
            pairs.extend([(a,0,b,0,1),(a,0,b,0,9)])
            pairs.append((a,int(not a.startswith("healthy")),b,int(not b.startswith("healthy")),9))
    for a,g,b,h,step in pairs:
        for r in range(130,256,4):
            paths = [SHARE/("trace-"+n)/f"g{gen}-s{step}-r{r}" for n,gen in ((a,g),(b,h))]
            for item in compare(*paths):
                out.write(json.dumps(dict(a=a,b=b,generations=[g,h],**item))+"\n")


if __name__=="__main__":
    round_diff(sys.argv[1:],sys.stdout)
