# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Record native checkpoint events for the real HCU validation runs."""

import importlib.metadata
import importlib
import inspect
import json
import logging
import os
from pathlib import Path
import runpy
import socket
import sys
import time


def main():
    import transformer_engine.pytorch

    # Match the already validated gfx936 runtime.
    sys.modules["transformer_engine.pytorch.optimizers"] = None
    import torch
    import megatron.bridge
    import megatron.core
    from megatron.bridge.training import checkpointing
    from megatron.core.optimizer import Adam
    from dynamic_checkpoint_fault_injector import inject, install_fault_hooks, scenario, selected, selected_step

    logging.basicConfig(level=logging.INFO)
    logging.getLogger("nvidia_resiliency_ext.checkpointing.async_ckpt.filesystem_async").setLevel(logging.DEBUG)
    root = Path(os.environ["FTCCL_VALIDATION_DIR"])
    rank = int(os.environ["RANK"])
    generation = int(os.environ.get("TORCHELASTIC_RESTART_COUNT", "0"))
    details = root / f"events.g{generation}.r{rank}.jsonl"

    def record(event, **fields):
        with details.open("a") as stream:
            stream.write(json.dumps({
                "event": event, "rank": rank, "generation": generation,
                "pid": os.getpid(), "host": socket.gethostname(), "wall_ns": time.time_ns(), **fields,
            }) + "\n")

    def tracker(state):
        if rank == 0:
            path = Path(state.cfg.checkpoint.save) / "latest_checkpointed_iteration.txt"
            if path.is_file():
                return int(path.read_text())
        return None

    native_schedule = checkpointing.schedule_async_save
    native_load = checkpointing.DefaultCheckpointManager.load

    def schedule(state, request):
        step = state.train_state.step
        queue = state.async_calls_queue

        def completed():
            record("committed", step=step, tracker=tracker(state))
            if selected_step("committed", step) and not os.environ.get("FTCCL_TEST_FAULT_PLAN"):
                inject("committed", step, os.getpid())

        request.add_finalize_fn(completed)
        record("submitting", step=step, tracker=tracker(state),
               writer=request.async_fn is not None, pending=queue.get_num_unfinalized_calls())
        native_schedule(state, request)
        caller = queue.persistent_caller
        record("submitted", step=step, tracker=tracker(state), pending=queue.get_num_unfinalized_calls(),
               writer=request.async_fn is not None, queue_cpu_shm=queue.cpu_shm_mode,
               worker_cpu_shm=caller.cpu_shm_mode, writer_pid=caller.process.pid if caller.process else None)

    def load(manager, ctx):
        result = native_load(manager, ctx)
        state = ctx.state.train_state
        record("loaded", step=state.step, samples=state.consumed_train_samples,
               scheduler=ctx.opt_param_scheduler.state_dict())
        return result

    checkpointing.schedule_async_save = schedule
    checkpointing.DefaultCheckpointManager.load = load
    train = importlib.import_module("megatron.bridge.training.train")
    install_fault_hooks(train, checkpointing, torch)
    native_training_log = train.training_log
    log_signature = inspect.signature(native_training_log)

    def training_log(*args, **kwargs):
        call = log_signature.bind(*args, **kwargs).arguments
        state = call["global_state"].train_state
        loss = call["loss_dict"].get("lm loss")
        if loss is not None:
            record("step", step=state.step, samples=state.consumed_train_samples,
                   loss=loss.item(), lr=call["learning_rate"], skipped=int(call["skipped_iter"]))
        if selected_step("step", state.step):
            inject("step", state.step, os.getpid(), samples=state.consumed_train_samples)
        return native_training_log(*args, **kwargs)

    train.training_log = training_log
    libs = sorted({
        line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
        if any(name in line for name in ("libftccl_midware.so", "librccl.so", "libgalaxyhip.so"))
    })
    record("started", world=int(os.environ["WORLD_SIZE"]), local_rank=int(os.environ["LOCAL_RANK"]),
           dcu_count=torch.cuda.device_count(), middleware=os.environ.get("LD_PRELOAD"), libraries=libs,
           bridge=megatron.bridge.__version__, core=megatron.core.__version__, torch=torch.__version__,
           nvrx=importlib.metadata.version("nvidia-resiliency-ext"), hip=torch.version.hip, optimizer=Adam.__module__)
    entry, *args = sys.argv[1:]
    if os.environ.get("FTCCL_TEST_FAULT_PLAN") and selected() in {"coordinator", "decision", "committed"}:
        sys.path.insert(0, str(Path(entry).resolve().parents[1] / "python"))
        from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint.controller import BridgeControl
        from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint.recovery import PLAN_FILE
        from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint import strategy

        evaluate = BridgeControl._evaluate
        control_record = BridgeControl._record
        publish = strategy.write_record

        def evaluate_with_fault(control, step, now):
            output = evaluate(control, step, now)
            if selected_step("coordinator", step) and control.rank == control.config.coordinator_rank:
                inject("coordinator", step, os.getpid(), reason=output[0].reason,
                       proposed_plan=output[0].plan.__dict__)
            return output

        def record_with_fault(control, event, step, **fields):
            control_record(control, event, step, **fields)
            if event == "decision" and fields["plan"] != fields["previous"] and selected_step("decision", step):
                inject("decision", step, os.getpid(), plan=fields["plan"], previous=fields["previous"])

        def publish_with_fault(path, value):
            publish(path, value)
            if path.name == "latest-committed.json" and selected_step("committed", value["step"]):
                plan = json.loads((Path(value["directory"]) / PLAN_FILE).read_text())["plan"]
                if plan["version"] >= scenario().get("min_plan_version", 0):
                    inject("committed", value["step"], os.getpid(), durable_plan=plan)

        BridgeControl._evaluate = evaluate_with_fault
        BridgeControl._record = record_with_fault
        strategy.write_record = publish_with_fault
    sys.argv = [entry, *args]
    try:
        runpy.run_path(entry, run_name="__main__")
    except SystemExit as error:
        if error.code not in (None, 0):
            raise
    record("finished")


if __name__ == "__main__":
    main()
