# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Process-scoped CPU SHM and resume RNG compatibility for Bridge workers."""

from contextlib import contextmanager
from functools import partial, partialmethod
from importlib import import_module

from megatron.bridge.training import checkpointing
from nvidia_resiliency_ext.checkpointing.async_ckpt.core import AsyncCallsQueue, PersistentAsyncCaller


@contextmanager
def cpu_shm_checkpointing():
    # Bridge's constructors do not forward the inherited CPU SHM flag in this release.
    save_strategy = checkpointing.TorchDistSaveShardedStrategy
    queue_init = AsyncCallsQueue.__init__
    warmup = AsyncCallsQueue.__dict__["warmup_persistent_caller"]
    schedule_call = PersistentAsyncCaller.schedule_async_call

    def schedule_with_completion(caller, request):
        if request.async_fn is None:
            # A warm worker still needs to acknowledge ranks with no planned writes.
            request = request._replace(async_fn=bool)
        return schedule_call(caller, request)

    try:
        checkpointing.TorchDistSaveShardedStrategy = partial(save_strategy, cpu_shm_mode=True)
        AsyncCallsQueue.__init__ = partialmethod(queue_init, cpu_shm_mode=True)
        AsyncCallsQueue.warmup_persistent_caller = classmethod(partial(warmup.__func__, cpu_shm_mode=True))
        PersistentAsyncCaller.schedule_async_call = schedule_with_completion
        yield
    finally:
        checkpointing.TorchDistSaveShardedStrategy = save_strategy
        AsyncCallsQueue.__init__ = queue_init
        AsyncCallsQueue.warmup_persistent_caller = warmup
        PersistentAsyncCaller.schedule_async_call = schedule_call


@contextmanager
def preserve_resume_data_rng():
    setup = import_module("megatron.bridge.training.setup")
    setup_data_iterators = setup.setup_data_iterators

    def setup_with_restored_rng(cfg, train_state, *args, **kwargs):
        if train_state.step == 0 or not cfg.checkpoint.load_rng or cfg.checkpoint.finetune:
            return setup_data_iterators(cfg, train_state, *args, **kwargs)
        # Bridge loads RNG before constructing new data iterators on resume.
        with setup._preserve_rng_state():
            return setup_data_iterators(cfg, train_state, *args, **kwargs)

    setup.setup_data_iterators = setup_with_restored_rng
    try:
        yield
    finally:
        setup.setup_data_iterators = setup_data_iterators
