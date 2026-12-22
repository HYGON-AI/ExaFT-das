#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Audit native states and inject one worker failure after a committed save."""

import importlib
import inspect
import json
import os
from pathlib import Path
import runpy
import signal
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch


def main():
    entry, *argv = sys.argv[1:]
    root = Path(argv[-1])
    request = json.loads((root / "request.json").read_text())
    slot = request["slot"]
    os.environ.update(RANK=str(slot["rank"]), LOCAL_RANK="0", WORLD_SIZE=str(request["world"]))
    victim = int(os.environ.get("WS_VICTIM", "1"))
    inject_step = int(os.environ.get("WS_INJECT_STEP", "3"))
    import transformer_engine.pytorch

    # Use the previously validated gfx936 Apex optimizer in both arms.
    sys.modules["transformer_engine.pytorch.optimizers"] = None
    import torch
    torch.use_deterministic_algorithms(True)
    from megatron.bridge.training import checkpointing as ckpt
    from megatron.core.optimizer import Adam

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dynamic_checkpoint"))
    from verify_case import state_digest

    def log(name, **data):
        generation_dir = Path(os.getenv("FTCCL_WORKER_DIR", root))
        with (generation_dir / "audit.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(event=name, ns=time.time_ns(), pid=os.getpid(), **data),
                                    allow_nan=False) + "\n")

    def snapshot(ctx, action):
        components = getattr(ctx.optimizer, "chained_optimizers", None) or [ctx.optimizer]
        optimizer = [dict(metadata=c.state_dict(), state=c.optimizer.state_dict()["state"],
                          parameters=c.get_parameters()) for c in components]
        rng = dict(python=ckpt.random.getstate(), numpy=ckpt.np.random.get_state(),
                   torch=torch.get_rng_state(), dcu=torch.cuda.get_rng_state(),
                   tracker=ckpt.tensor_parallel.get_cuda_rng_tracker().get_states())
        state = ctx.state.train_state
        log(action, step=state.step, samples=state.consumed_train_samples,
            model=state_digest([model.state_dict() for model in ctx.model]),
            optimizer=state_digest(optimizer), scheduler=state_digest(ctx.opt_param_scheduler.state_dict()),
            rng=state_digest(rng))

    manager = ckpt.DefaultCheckpointManager
    native_save, native_load = manager.save, manager.load

    def save(self, ctx, callback_manager):
        snapshot(ctx, "save")
        return native_save(self, ctx, callback_manager)

    def load(self, ctx):
        result = native_load(self, ctx)
        snapshot(ctx, "load")
        return result

    manager.save = save
    manager.load = load
    train = importlib.import_module("megatron.bridge.training.train")
    pretrain = importlib.import_module("megatron.bridge.training.pretrain")
    train_loop = pretrain.train
    signature = inspect.signature(train.training_log)
    diagnostic = int(os.getenv("WS_TRACE_STEPS") or 0)

    def observe(training_log, *args, **kwargs):
        call = signature.bind(*args, **kwargs).arguments
        state = call["global_state"]
        step = state.train_state.step
        loss = call["loss_dict"].get("lm loss")
        torch.cuda.synchronize()
        log("update", step=step, samples=state.train_state.consumed_train_samples,
            skipped=int(call["skipped_iter"]), loss=loss.item() if loss is not None else None)
        if diagnostic:
            snapshot(context, "after_update")
            if step == diagnostic:
                state.cfg.train.train_iters = step
                state.cfg.checkpoint.save = None
        if int(os.environ["FTCCL_GENERATION"]) == 0 and step == inject_step:
            ckpt.maybe_finalize_async_save(state, state.cfg.checkpoint, blocking=True)
            torch.distributed.barrier()
            if slot["rank"] == victim:
                committed = json.loads((root.parent / "committed.json").read_text())
                if (committed["step"] != inject_step - 1 or committed["job"] != slot["job"]
                        or committed["generation"] != 0 or committed["world"] != request["world"]):
                    raise RuntimeError("fault requires the previous global commit")
                log("inject", step=step, signal="SIGKILL")
                os.kill(os.getpid(), signal.SIGKILL)
        return training_log(*args, **kwargs)

    context = None

    def audited_train(*args, **kwargs):
        nonlocal context
        params = inspect.signature(train_loop).bind(*args, **kwargs).arguments
        if int(os.environ["FTCCL_GENERATION"]) == 0:
            context = SimpleNamespace(model=params["model"], optimizer=params["optimizer"],
                                      opt_param_scheduler=params["scheduler"], state=params["global_state"])
            snapshot(context, "initial")
            if diagnostic:
                if victim >= 0 or diagnostic not in (1, 2):
                    raise RuntimeError("diagnostics require one or two no-fault steps")
                from diagnose_step import trace_first_updates
                trace_first_updates(context, root, state_digest, capture=diagnostic == 1)
        native_log = train.training_log
        with patch.object(train, "training_log", lambda *a, **kw: observe(native_log, *a, **kw)):
            return train_loop(*args, **kwargs)

    pretrain.train = audited_train
    log("optimizer", module=Adam.__module__)
    sys.argv = [entry, *argv]
    runpy.run_path(entry, run_name="__main__")


if __name__ == "__main__":
    main()
