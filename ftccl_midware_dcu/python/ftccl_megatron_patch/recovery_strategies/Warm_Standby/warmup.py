# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Warm rank-local Megatron kernels in the standby process before rendezvous."""

import random

import numpy as np
import torch
from megatron.bridge.training import initialize
from megatron.core.fusions.fused_bias_dropout import bias_dropout_add_fused_train
from megatron.core.fusions.fused_bias_swiglu import bias_swiglu_impl


def _warmup_fusions(model, micro_batch_size):
    # These dense fusions take local activations only. Never build a parallel
    # layer or initialize Megatron's parallel RNG tracker before native setup.
    warmed = {}
    tp = model.tensor_model_parallel_size
    seq = model.seq_length // model.context_parallel_size
    dtype = model.params_dtype

    def activation(tokens, width, dtype=dtype):
        return torch.ones((tokens, micro_batch_size, width), device="cuda",
                          dtype=dtype, requires_grad=True)

    if model.bias_dropout_fusion:
        tokens = seq // tp if model.sequence_parallel else seq
        x = activation(tokens, model.hidden_size)
        residual_dtype = torch.float32 if model.fp32_residual_connection else dtype
        residual = activation(tokens, model.hidden_size, residual_dtype)
        bias = x.new_zeros((model.hidden_size,), requires_grad=True) if model.add_bias_linear else None
        output = bias_dropout_add_fused_train((x, bias), residual, model.hidden_dropout)
        inputs = (x, residual) if bias is None else (x, residual, bias)
        torch.autograd.grad(output, inputs, grad_outputs=torch.ones_like(output))
        warmed["bias_dropout_add"] = dict(
            shape=list(x.shape), dtype=str(dtype), dropout=model.hidden_dropout, bias=bias is not None
        )
        del x, residual, bias, inputs, output

    if (model.bias_activation_fusion and model.gated_linear_unit
            and model.activation_func is torch.nn.functional.silu
            and not model.use_te_activation_func and not model.num_moe_experts):
        # FC1 gathers the sequence and produces both gate and value shards.
        width = 2 * (model.ffn_hidden_size // tp)
        x = activation(seq, width)
        bias = x.new_zeros((width,), requires_grad=True) if model.add_bias_linear else None
        output = bias_swiglu_impl(
            x, bias, fp8_input_store=model.activation_func_fp8_input_store,
            clamp_value=model.activation_func_clamp_value,
            gate_clamp_scale=model.activation_func_tanh_clamp_scale,
            linear_clamp_scale=model.activation_func_tanh_clamp_scale_linear,
        )
        inputs = (x,) if bias is None else (x, bias)
        torch.autograd.grad(output, inputs, grad_outputs=torch.ones_like(output))
        warmed["swiglu"] = dict(shape=list(x.shape), dtype=str(dtype), bias=bias is not None)
    return warmed


def warmup_training_ops(model, micro_batch_size):
    """Run disposable forward/backward work without accumulating parameter gradients."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]), torch.enable_grad():
            initialize.set_jit_fusion_options(model, micro_batch_size)
            warmed = _warmup_fusions(model, micro_batch_size)
            torch.cuda.synchronize()
            return warmed
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.cuda.empty_cache()
