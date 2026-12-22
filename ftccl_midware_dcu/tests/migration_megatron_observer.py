# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Test-only observation of full final state and pre-reduction per-rank losses."""
import functools
import inspect
import os
from pathlib import Path
import runpy
import sys

import torch
import megatron.training.training as training
from ftccl_megatron_patch import migration
from ftccl_megatron_patch.migration_runtime import capture

original = training.post_training_step_callbacks
signature = inspect.signature(original)
original_schedule = training.get_forward_backward_func
pending_losses = None


def observed_schedule(*args, **kwargs):
    schedule = original_schedule(*args, **kwargs)

    @functools.wraps(schedule)
    def run(*args, **kwargs):
        global pending_losses
        losses = schedule(*args, **kwargs)
        pending_losses = [{key: value.detach().cpu().tolist() for key, value in batch.items()}
                          for batch in losses]
        return losses
    return run


@functools.wraps(original)
def observe(*args, **kwargs):
    bound = signature.bind(*args, **kwargs).arguments
    training_args = training.get_args()
    root = Path(os.environ['FTCCL_MIGRATION_DIR'])
    migration.write_json(root / f'local-loss.{training_args.rank}.{bound["iteration"]}.json',
                         {'rank': training_args.rank, 'iteration': bound['iteration'],
                          'losses': pending_losses})
    result = original(*args, **kwargs)
    if bound['iteration'] == training_args.train_iters:
        training_args.iteration = bound['iteration']
        payload = capture(training_args, bound['model'], bound['optimizer'], bound['opt_param_scheduler'])
        torch.save(payload, root / f'final.{training_args.rank}.pt')
    return result


training.get_forward_backward_func = observed_schedule
training.post_training_step_callbacks = observe
sys.argv = sys.argv[1:]
sys.path.insert(0, str(Path(sys.argv[0]).parent))
runpy.run_path(sys.argv[0], run_name='__main__')
