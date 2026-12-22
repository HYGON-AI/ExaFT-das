# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Two-step, no-fault diagnostic for the first differing tensor. Experiment only."""

import json
import sys

import torch


def trace_first_updates(ctx, root, digest, *, capture=False):
    model, = ctx.model
    index = 0
    path = root / "trace.jsonl"
    stream = path.open("w", buffering=65536)
    sample = {}
    native_reduce = torch.distributed.all_reduce

    def write(kind, **fields):
        stream.write(json.dumps(dict(kind=kind, step=ctx.state.train_state.step + 1, micro=index,
                                     **fields), allow_nan=False) + "\n")

    def tensors(value):
        if torch.is_tensor(value):
            yield value
        elif isinstance(value, (tuple, list)):
            for item in value:
                yield from tensors(item)
        elif isinstance(value, dict):
            for key in sorted(value):
                yield from tensors(value[key])

    def input_hook(module, args, kwargs):
        nonlocal index
        index += 1
        inputs = {k: digest(list(tensors(v))) for k, v in kwargs.items()}
        write("input", args=digest(list(tensors(args))), kwargs=inputs,
              rng=digest([torch.get_rng_state(), torch.cuda.get_rng_state()]))

    def observe(name):
        def output_hook(module, args, result):
            # Record only values, never object identities, storage or autograd metadata.
            values = list(tensors(result))
            if values:
                write("output", module=name, op=type(module).__name__,
                      shapes=[list(t.shape) for t in values], sha=digest(values))
                if capture and root.name == "g0-r14" and index == 5:
                    if name.endswith("decoder.layers.4.mlp.linear_fc1"):
                        sample["fc1"] = values[0].detach().cpu()
                    if name.endswith("decoder.layers.4.mlp.linear_fc2"):
                        sample.update(x=args[0].detach().cpu(), w=module.weight.detach().cpu(),
                                      y=values[0].detach().cpu())
                        torch.save(sample, root / "mlp-input.pt")
                        write("sample", hashes={k: digest([v]) for k, v in sample.items()})
                        sample.clear()
        return output_hook

    def loss_reduce(tensor, *args, **kwargs):
        caller = sys._getframe(1).f_code
        if (tensor.numel() == 2 and caller.co_name == "train_step"
                and caller.co_filename.endswith("/bridge/training/train.py")):
            local = tensor.detach().cpu().tolist()
            result = native_reduce(tensor, *args, **kwargs)
            write("loss_reduce", local=local, reduced=tensor.detach().cpu().tolist())
            stream.flush()
            return result
        return native_reduce(tensor, *args, **kwargs)

    for name, module in model.named_modules():
        if type(module).__name__ == "GPTModel":
            module.register_forward_pre_hook(input_hook, with_kwargs=True)
        if name and (".decoder.layers." in name or "embedding" in name or "output_layer" in name
                     or "final_layernorm" in name or type(module).__name__ == "GPTModel"):
            module.register_forward_hook(observe(name))

    def backward(grad):
        write("grad", sha=digest(grad))
        stream.flush()
        return grad

    def monitor_embedding(_module, _args, result):
        if torch.is_tensor(result) and result.requires_grad:
            result.register_hook(backward)

    for name, module in model.named_modules():
        if name.endswith(".embedding"):
            module.register_forward_hook(monitor_embedding)
    torch.distributed.all_reduce = loss_reduce
