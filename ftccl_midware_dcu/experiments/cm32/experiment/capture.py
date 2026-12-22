# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Cold/Warm/Healthy experiment only. Preserve real operands across buffer reuse."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from collections import Counter
from contextlib import ExitStack
from unittest.mock import patch

import torch

SOURCE = 206
WATCH = (1, 9)


def bits(t):
    return t.reshape(-1).view(torch.uint8).numpy()


def copy(t):
    return t.detach().to("cpu", copy=True, memory_format=torch.contiguous_format)


class Capture(ExitStack):
    def __init__(self, context, slot, group, flags, directory, generation):
        super().__init__()
        self.rank = slot["rank"]
        self.source = self.rank == SOURCE
        self.enabled = SOURCE in group
        self.step = int(context.state.train_state.step) + 1
        self.directory = Path(directory)
        self.gen = generation
        self.meta = dict(rank=self.rank, host=slot["host"], device=slot["device"],
                         generation=generation, dp=group, flags=flags, pid=os.getpid(),
                         job=slot["job"], case=os.environ["WS_CASE"])
        self.names = {p: name for model in context.model for name, p in model.named_parameters()}
        self.parts = getattr(context.optimizer, "chained_optimizers", None) or [context.optimizer]
        self.raw, self.events, self.counts = {}, [], Counter()
        self.hooks = []

    def __enter__(self):
        if not self.enabled:
            return self
        if self.source:
            self.blas = ctypes.CDLL(None)
            self.blas.ws_begin.restype = self.blas.ws_end.restype = None
            self.blas.ws_end.argtypes = [ctypes.POINTER(ctypes.c_int)]
            self.grad_names = {p.main_grad.data_ptr(): n for p, n in self.names.items()
                               if getattr(p, "main_grad", None) is not None}
            for mod in ("fused_weight_gradient_mlp_cuda", "transformer_engine.pytorch.module.linear",
                        "transformer_engine.pytorch.module.layernorm_linear",
                        "transformer_engine.pytorch.module.layernorm_mlp"):
                m = sys.modules.get(mod)
                attr = "wgrad_gemm_accum_fp32" if mod.startswith("fused") else "general_gemm"
                if m and hasattr(m, attr):
                    self.hooks.append(mod + "." + attr)
                    self.enter_context(patch.object(m, attr, self.wgrad(mod, attr, getattr(m, attr))))
        for part in self.parts:
            self.enter_context(patch.object(part.optimizer, "step", self.adam(part, part.optimizer.step)))
        return self

    def put(self, key, x):
        if key in self.raw:
            raise RuntimeError("duplicate tensor " + key)
        self.raw[key] = copy(x)

    def wgrad(self, mod, attr, fn):
        apex = mod.startswith("fused")
        def call(*args, **kw):
            if self.step not in WATCH or (not apex and kw.get("layout") != "NT"):
                return fn(*args, **kw)
            x, dy = args[:2]
            out = args[2] if apex else kw.get("out")
            name = self.grad_names.get(out.data_ptr()) if torch.is_tensor(out) else None
            if name is None:
                name = "unmapped." + mod + "." + str(tuple(dy.shape))
            self.counts[name] += 1
            key = "wgrad/" + name + "/" + str(self.counts[name])
            self.put(key + "/x", x)
            self.put(key + "/dy", dy)
            accumulate = apex or bool(kw.get("accumulate")) or bool(kw.get("beta"))
            if accumulate and out is not None:
                self.put(key + "/prior", out)
            params = {k: v if isinstance(v, (int, float, str, bool, type(None))) else str(v.dtype)
                      if torch.is_tensor(v) else str(v) for k, v in kw.items() if k != "out"}
            observed = (ctypes.c_int * 4)()
            self.blas.ws_begin()
            try:
                result = fn(*args, **kw)
            finally:
                self.blas.ws_end(observed)
            self.put(key + "/output", out if out is not None else result[0])
            lt, idx, ex, algo = observed
            self.events.append(dict(key=key, op=mod + "." + attr, kwargs=params,
                                    microbatch=self.counts[name], accumulate=accumulate,
                                    x_stride=x.stride(), dy_stride=dy.stride(),
                                    hipblasLt_calls=lt, hipblasGemmEx_calls=ex,
                                    solution_index=idx if lt == 1 and idx >= 0 else None,
                                    gemmex_enum=algo if ex == 1 else None,
                                    algorithm_status="observed" if lt == 1 and idx >= 0 else
                                    "enum_only" if ex == 1 else "unavailable"))
            return result
        return call

    def before_reduce(self, index, inp, out):
        if not self.enabled or self.step not in WATCH:
            return
        start = self.meta["dp"].index(self.rank) * out.numel()
        view = inp.reshape(-1)
        key = "reduce/" + str(index)
        if self.source:
            self.put(key + "/full_input", view)
            offsets = {}
            for param, name in self.names.items():
                grad = getattr(param, "main_grad", None)
                if grad is None or grad.dtype != inp.dtype:
                    continue
                offset = (grad.data_ptr() - inp.data_ptr()) // inp.element_size()
                if 0 <= offset and offset + grad.numel() <= inp.numel():
                    offsets[name] = [offset, grad.numel()]
            self.events.append(dict(key=key, offsets=offsets))
        self.put(key + "/local_input", view[start:start+out.numel()])
        # The old 32-node replay first differed in the shards reduced to 222 and 242.
        # Keep all summands for these outputs, even on ranks that do not own them.
        for owner in (222, 242):
            if not self.source and self.rank != owner and owner in self.meta["dp"]:
                offset = self.meta["dp"].index(owner) * out.numel()
                self.put(key + "/to_r" + str(owner), view[offset:offset+out.numel()])
        self.events.append(dict(key=key, input_elements=inp.numel(), local_offset=start,
                                output_elements=out.numel()))

    def after_reduce(self, pending):
        if self.enabled and self.step in WATCH:
            for i, (_, _, out) in enumerate(pending):
                self.put("reduce/%d/output" % i, out)

    def adam(self, part, fn):
        def snapshot(stage):
            for model_param, (gi, pi) in part.model_param_group_index_map.items():
                group = part.optimizer.param_groups[gi]
                p = group["params"][pi]
                state = part.optimizer.state.get(p, {})
                key = "adam/" + self.names[model_param] + "/" + stage
                self.put(key + "/param", p)
                if p.grad is not None:
                    self.put(key + "/grad", p.grad)
                for field in ("exp_avg", "exp_avg_sq"):
                    if field in state:
                        self.put(key + "/" + field, state[field])
                span = part._get_model_param_range_map(model_param)["param"]
                self.events.append(dict(key=key, start=span.start, end=span.end,
                                        uninitialized=not state, lr=float(group["lr"]),
                                        adam_step=int(state.get("step", group.get("step", 0)) or 0)))
        def step(*args, **kw):
            if self.step not in WATCH:
                return fn(*args, **kw)
            snapshot("before")
            value = fn(*args, **kw)
            snapshot("after")
            return value
        return step

    def finish(self, step):
        if step != self.step:
            raise RuntimeError(f"trace step {self.step} disagrees with Bridge {step}")
        self.step += 1
        if not self.enabled or step not in WATCH:
            return
        started = time.time_ns()
        target = self.directory / f"g{self.gen}-s{step}-r{self.rank}"
        target.mkdir(mode=0o770)
        manifest = {k: dict(dtype=str(t.dtype), shape=list(t.shape),
                            sha256=hashlib.sha256(bits(t)).hexdigest()) for k, t in self.raw.items()}
        tmp = target / "data.pt.part"
        torch.save(self.raw, tmp)
        tmp.rename(target / "data.pt")
        libs = sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                       if any(x in line for x in ("libhipblas", "librocblas", "blas_trace.so", "libftccl"))})
        meta = dict(**self.meta, step=step, hooks=self.hooks, events=self.events, tensors=manifest, libraries=libs,
                    bytes=(target / "data.pt").stat().st_size, write_start_ns=started, end_ns=time.time_ns())
        marker = target / "manifest.tmp"
        marker.write_text(json.dumps(meta, allow_nan=False))
        marker.rename(target / "manifest.json")
        self.events.clear()
        self.raw.clear()
        self.counts.clear()
        return dict(directory=target.name, tensors=len(manifest), bytes=meta["bytes"],
                    write_ns=meta["end_ns"] - started)
