# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Run on CPU in the training image. No model, FTCCL, Slurm or HCU required."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from experiment.capture import Capture, bits

def run(directory, generation, initial, backend, delta):
    p = torch.nn.Parameter(torch.ones(2, 2))
    p.main_grad = torch.zeros_like(p)
    buf = p.main_grad
    model = NS(named_parameters=lambda: [("output_layer.weight", p)])
    adam = torch.optim.Adam([p], lr=0.01)
    part = NS(optimizer=adam, model_param_group_index_map={p:(0,0)},
              _get_model_param_range_map=lambda v: {"param":NS(start=0, end=4)})
    state = NS(train_state=NS(step=initial))
    context = NS(model=[model], optimizer=part, state=state)
    slot = dict(host="test", rank=206, job="cpu", device=6)
    mod = "fused_weight_gradient_mlp_cuda" if backend == "apex" else "transformer_engine.pytorch.module.linear"
    attr = "wgrad_gemm_accum_fp32" if backend == "apex" else "general_gemm"
    def compute(x, dy, out, **kw):
        out.add_(dy.float().T @ x.float())
        out[0, 1] += delta
    module = NS(**{attr:compute})
    start = initial + 1
    # No preload or /proc on the development Mac. Never invent an algorithm ID.
    def end(values):
        values[:] = (0, -1, 0, -1)
    lib = NS(ws_begin=lambda: None, ws_end=end)
    read_text = Path.read_text
    with patch.dict(sys.modules, {mod:module}), patch.dict(os.environ, WS_CASE="warm"), \
         patch("experiment.capture.ctypes.CDLL", return_value=lib), \
         patch.object(Path, "read_text", lambda p: "" if str(p) == "/proc/self/maps" else read_text(p)):
        with Capture(context, slot, [206], [False,False,True], directory, generation) as cap:
            for step in range(start, start+2):
                x = torch.tensor([[1., 3.], [2., 4.]], dtype=torch.bfloat16)
                dy = x + 2
                if backend == "apex":
                    module.wgrad_gemm_accum_fp32(x, dy, buf)
                else:
                    module.general_gemm(x, dy, out=buf, grad=True, layout="NT", accumulate=True)
                x.zero_()
                old = buf.clone()
                cap.before_reduce(0, buf, buf)
                buf.mul_(2)
                cap.after_reduce([(4, None, buf)])
                p.grad = buf.clone()
                adam.step()
                buf.zero_()
                receipt = cap.finish(step)
                if step != start:
                    assert receipt is None
                    continue
                folder = directory/receipt["directory"]
                data = torch.load(folder/"data.pt", map_location="cpu", weights_only=True, mmap=True)
                meta = json.loads((folder/"manifest.json").read_text())
                for key,t in data.items():
                    assert hashlib.sha256(bits(t)).hexdigest() == meta["tensors"][key]["sha256"]
                assert torch.equal(data["reduce/0/full_input"], old.reshape(-1))
                assert torch.equal(data["reduce/0/output"], 2*old)
                assert torch.equal(data["adam/output_layer.weight/before/grad"], 2*old)
                assert torch.equal(data["adam/output_layer.weight/before/param"], torch.ones_like(p))
                assert torch.equal(data["adam/output_layer.weight/after/param"], p)
                assert "adam/output_layer.weight/after/exp_avg_sq" in data
                assert data["wgrad/output_layer.weight/1/x"][0,0].item() == 1
                assert torch.equal(data["wgrad/output_layer.weight/1/output"], old)
                assert meta["events"][0]["solution_index"] is None
        assert getattr(module, attr) is compute
    print("PASS", backend, generation, start, "immutable operands, aliased reduction, Adam, manifest")

def check(root):
    # Non-source rank keeps the actual inputs for both suspect reduction outputs.
    group = list(range(130,256,4))
    ctx = NS(state=NS(train_state=NS(step=8)),optimizer=NS(),model=[])
    with patch.dict(os.environ,WS_CASE="cold"):
        cap = Capture(ctx,dict(host="host16",device=2,rank=130,job="cpu"),group,
                      [False,False,True],root,0)
        inp = torch.arange(64.)
        cap.before_reduce(0,inp,inp[:2])
        inp.zero_()
        assert cap.raw["reduce/0/to_r222"].tolist()==[46.,47.]
        assert cap.raw["reduce/0/to_r242"].tolist()==[56.,57.]
        off = Capture(ctx,dict(host="host0",device=0,rank=0,job="cpu"),[0],
                      [False,False,True],root,0)
        assert off.finish(9) is None and off.step==10 and not off.raw
        print("PASS rank 222/242 contributions copied before reuse, non-target step tracking")
    run(root, 0, 0, "apex", 0)
    run(root, 0, 8, "te", 0)
    run(root, 1, 8, "te", 1)
    assert len(list(root.glob("*/manifest.json"))) == 3
    assert not list(root.rglob("*.part"))
    from raw_diff import compare
    rows = list(compare(root/"g0-s9-r206", root/"g1-s9-r206"))
    delta, = [r for r in rows if r.get("tensor","").endswith("/full_input")]
    assert (delta["first_index"], delta["count"], delta["max_abs"]) == (1,1,1.)
    assert delta["parameter"] == ["output_layer.weight",1]
    assert not any(k.endswith(("/x","/dy")) for k in [r["tensor"] for r in rows[1:]])
    print("PASS raw replay difference located at output_layer.weight[1]")

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        check(Path(d))
