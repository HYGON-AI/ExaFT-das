# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Native Bridge persistence. Publish a source only after the global save barrier."""

from importlib import import_module
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

from megatron.bridge.training import checkpointing
from megatron.bridge.training.utils.checkpoint_utils import checkpoint_exists, get_checkpoint_name
from megatron.bridge.utils.instantiate_utils import target_allowlist

from ...bridge_checkpoint import cpu_shm_checkpointing, preserve_resume_data_rng
from .protocol import publish, read, record


class StandbyCheckpointManager(checkpointing.DefaultCheckpointManager):
    def __init__(self, checkpoint_config):
        cfg = checkpoint_config
        if not (cfg.ckpt_format == "torch_dist" and cfg.async_save and cfg.use_persistent_ckpt_worker
                and cfg.async_ckpt_use_cpu_shm and cfg.save_rng and cfg.load_rng
                and cfg.save_optim and cfg.load_optim and not cfg.finetune and cfg.save_interval):
            raise ValueError("Warm_Standby requires full-state persistent CPU SHM checkpoints")
        if (cfg.non_persistent_save_interval or cfg.most_recent_k in (0, 1)
                or cfg.save_retain_interval is not None):
            raise ValueError("keep at least two ordinary Bridge checkpoints")
        super().__init__(cfg)

    def load(self, ctx):
        result = super().load(ctx)
        directory = Path(os.environ["FTCCL_WORKER_DIR"])
        state = ctx.state.train_state
        if int(os.environ["FTCCL_GENERATION"]):
            source = read(directory.parent / "restore.json")
            if (state.step != source["step"] or state.consumed_train_samples != source["samples"]
                    or str(self.checkpoint_config.load) != source["directory"]):
                raise RuntimeError("Bridge restored a different training position")
            record(directory / "events.jsonl", "RESTORED", step=state.step,
                   samples=state.consumed_train_samples, pid=os.getpid())
        return result


def _restore_path(directory, spec):
    slot = spec["slot"]
    source = read(directory.parent / "restore.json")
    path = get_checkpoint_name(str(directory.parent / "checkpoints"), source["step"])
    if (source["job"] != slot["job"] or source["generation"] + 1 != slot["generation"]
            or source["world"] != spec["world"] or source["directory"] != path
            or not checkpoint_exists(path)):
        raise RuntimeError("expected native checkpoint unavailable")
    return path


def _prepare_standby(directory, state):
    from megatron.bridge.training import initialize
    from .warmup import warmup_training_ops

    cfg = state.cfg
    state.initialize_async_checkpoint_worker()
    queue = state.async_calls_queue
    writer = queue._warmup_persistent_caller
    if not queue.cpu_shm_mode or not writer.cpu_shm_mode or not writer.process.is_alive():
        raise RuntimeError("standby requires a prewarmed CPU SHM writer")
    tokenizer = state.tokenizer
    initialize.compile_helpers()
    # Keep the native seeded setup after rendezvous. Only the standby runs this pass.
    warmed = warmup_training_ops(cfg.model, cfg.train.micro_batch_size)
    record(directory / "events.jsonl", "PREWARMED", pid=os.getpid(), cpu_shm=True,
           tokenizer=type(tokenizer).__name__, jit=True, writer_pid=writer.process.pid,
           forward_backward=warmed)
    return tokenizer


def train(directory, spec, ready=None):
    slot = spec["slot"]
    manager = f"{StandbyCheckpointManager.__module__}.StandbyCheckpointManager"
    target_allowlist.add_exact(manager)
    args = [
        spec["recipe"], *spec["args"], f"checkpoint.custom_manager_class={manager}",
        f"checkpoint.save={directory.parent / 'checkpoints'}", "checkpoint.ckpt_format=torch_dist",
        "checkpoint.async_save=true", "checkpoint.use_persistent_ckpt_worker=true",
        "checkpoint.async_ckpt_use_cpu_shm=true",
    ]
    if slot["generation"] and not spec["standby"]:
        args.extend([f"checkpoint.load={_restore_path(directory, spec)}", "checkpoint.ckpt_step=null"])

    pretrain = import_module("megatron.bridge.training.pretrain")
    native_setup = pretrain.setup

    def setup(state, *positional, **kwargs):
        if spec["standby"]:
            tokenizer = _prepare_standby(directory, state)
            ready()
            state.cfg.checkpoint.load = _restore_path(directory, spec)
            state.cfg.checkpoint.ckpt_step = None
            # Resume this same setup with the prepared tokenizer and dataset helper.
            with (patch("megatron.bridge.training.setup.build_tokenizer", lambda cfg: tokenizer),
                  patch("megatron.bridge.training.initialize.compile_helpers", lambda: None)):
                result = native_setup(state, *positional, **kwargs)
        else:
            result = native_setup(state, *positional, **kwargs)
            if ready is not None:
                ready()
        record(directory / "events.jsonl", "TRAIN_ENTER", pid=os.getpid(), step=state.train_state.step)
        return result

    native_schedule = checkpointing.schedule_async_save

    def schedule(state, request):
        step = state.train_state.step
        saved = dict(job=slot["job"], generation=slot["generation"], world=spec["world"],
                     step=step, samples=state.train_state.consumed_train_samples,
                     directory=get_checkpoint_name(state.cfg.checkpoint.save, step))

        def committed():
            if slot["rank"] == 0:
                publish(directory.parent / "committed.json", saved)
            record(directory / "events.jsonl", "COMMITTED", **saved)

        # Bridge has already appended its metadata finalizer and global barrier here.
        request.add_finalize_fn(committed)
        native_schedule(state, request)
        queue = state.async_calls_queue
        if not (queue.cpu_shm_mode and queue.persistent_caller.cpu_shm_mode):
            raise RuntimeError("NVRx CPU SHM disabled")
        record(directory / "events.jsonl", "SUBMITTED", step=step, queue_cpu_shm=queue.cpu_shm_mode,
               worker_cpu_shm=queue.persistent_caller.cpu_shm_mode,
               writer_pid=queue.persistent_caller.process.pid)

    with (cpu_shm_checkpointing(), preserve_resume_data_rng(),
          patch.object(pretrain, "setup", setup),
          patch.object(checkpointing, "schedule_async_save", schedule), patch.object(sys, "argv", args)):
        runpy.run_path(spec["recipe"], run_name="__main__")
