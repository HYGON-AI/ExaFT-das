# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""CPU integration harness for the actual migration adapter.

Uses real torch/Gloo/Adam and a small Megatron API fixture. It does not claim
HCU or bundled-Megatron coverage.
"""
import os
from pathlib import Path
import random
import sys
import types
import time

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from ftccl_megatron_patch import migration


def module(name):
    value = types.ModuleType(name)
    sys.modules[name] = value
    return value


megatron = module("megatron")
core = module("megatron.core")
parallel = module("megatron.core.parallel_state")
public = module("megatron.training")
training = module("megatron.training.training")
globals_module = module("megatron.training.global_vars")
rerun = module("megatron.core.rerun_state_machine")
tensor_parallel = module("megatron.core.tensor_parallel")
rng_module = module("megatron.core.tensor_parallel.random")
core.parallel_state = parallel
tracker = types.SimpleNamespace(get_states=lambda: {}, set_states=lambda states: None)
rng_module.get_cuda_rng_tracker = lambda: tracker
rerun.destroy_rerun_state_machine = lambda: None
globals_module.unset_global_variables = lambda: None
runtime = module("ftccl_megatron_patch.runtime")
runtime._clear_device_mesh_cache = lambda: None
runtime._destroy_model_parallel_for_recovery = lambda ps: None
runtime._discover_training_modules = lambda: (training,)
torch.cuda.synchronize = lambda: None
torch.cuda.empty_cache = lambda: None
# At this safe point all Gloo operations have completed. Abort is NCCL-specific;
# Gloo uses its normal local teardown in this CPU harness.
dist.distributed_c10d._abort_process_group = dist.destroy_process_group

rank = int(os.environ["RANK"])
root = Path(os.environ["FTCCL_MIGRATION_DIR"])
args = None


def setup_model_and_optimizer():
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.9)
    return [model], optimizer, scheduler


def train_step(model, optimizer):
    if (os.environ.get("FTCCL_MIGRATION_FAULT_MODE") == "1"
            and os.environ.get("FTCCL_MIGRATION_GENERATION", "0") == "0"
            and rank == 1 and args.iteration == 3):
        time.sleep(10)  # The peer blocks in real Gloo while the parent injects SIGKILL.
    x = torch.randn(4, 3) + random.random() + float(np.random.rand())
    y = torch.randn(4, 2)
    output = torch.nn.functional.dropout(model[0](x), p=0.2, training=True)
    loss = (output - y).square().mean()
    optimizer.zero_grad()
    loss.backward()
    for param in model[0].parameters():
        dist.all_reduce(param.grad)
        param.grad.div_(args.world_size)
    optimizer.step()
    return float(loss)


def callback(model, optimizer, opt_param_scheduler, iteration):
    pass


def pretrain(store=None):
    global args
    args = types.SimpleNamespace(
        rank=rank, world_size=2, iteration=0, consumed_train_samples=0,
        consumed_valid_samples=0, num_floating_point_operations_so_far=0.0,
        train_iters=6, micro_batch_size=4, global_batch_size=8,
        seed=123, num_workers=0, dataloader_type="single", cuda_graph_impl="none",
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1,
        context_parallel_size=1, expert_model_parallel_size=1,
        load=None, pretrained_checkpoint=None,
    )
    dist.init_process_group("gloo", store=store, rank=rank, world_size=2)
    torch.manual_seed(123)
    random.seed(1000 + rank)
    np.random.seed(2000 + rank)
    model, optimizer, scheduler = training.setup_model_and_optimizer()
    losses = []
    while args.iteration < args.train_iters:
        loss = training.train_step(model, optimizer)
        scheduler.step()
        args.iteration += 1
        args.consumed_train_samples += args.global_batch_size
        losses.append((args.iteration, loss))
        training.post_training_step_callbacks(model, optimizer, scheduler, args.iteration)
    from ftccl_megatron_patch.migration_runtime import capture
    payload = capture(args, model, optimizer, scheduler)
    migration.write_json(root / f"values.{rank}.json", {"digest": payload["digest"], "losses": losses})
    # Real Megatron advances a local iteration counter, not args.iteration.
    # Completion must use the post-step callback rather than this stale field.
    args.iteration = 0
    dist.barrier()
    dist.destroy_process_group()


training.pretrain = public.pretrain = pretrain
training.setup_model_and_optimizer = setup_model_and_optimizer
training.post_training_step_callbacks = callback
training.train_step = train_step
training.get_args = lambda: args
training.get_tensorboard_writer = lambda: None

if os.environ.get("MIGRATION_CONTROL") == "1":
    from datetime import timedelta
    store = dist.TCPStore("127.0.0.1", int(os.environ["MASTER_PORT"]), 2, rank == 0,
                          timedelta(seconds=40), wait_for_workers=False)
    pretrain(store)
else:
    from ftccl_megatron_patch.migration_runtime import install_migration_runtime
    install_migration_runtime()
    public.pretrain()
