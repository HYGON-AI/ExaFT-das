# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Megatron fixed-rank migration from a committed iteration snapshot.

Both survivors and replacements execute the same pretrain initialization.
Only the failed operating-system processes are restarted.
"""
from __future__ import annotations

import dataclasses
import functools
import gc
import hashlib
import inspect
import os
import random
import sys
import time
from datetime import timedelta
from pathlib import Path

from . import migration, migration_state, state


class _Migrate(BaseException):
    """Unwind pretrain completely before releasing the old training objects."""


def topology(args) -> dict:
    keys = (
        "world_size", "tensor_model_parallel_size", "pipeline_model_parallel_size",
        "context_parallel_size", "expert_model_parallel_size", "micro_batch_size",
        "global_batch_size", "num_layers", "hidden_size", "num_attention_heads",
        "seq_length", "seed", "bf16", "fp16", "train_iters",
        "use_megatron_fsdp", "use_distributed_optimizer",
        "data_parallel_sharding_strategy", "num_distributed_optimizer_instances",
        "outer_dp_sharding_strategy", "enable_full_sharding_in_hsdp",
    )
    return {key: getattr(args, key, None) for key in keys}


def validate_args(args) -> None:
    for key in ("tensor_model_parallel_size", "pipeline_model_parallel_size",
                "context_parallel_size", "expert_model_parallel_size"):
        if getattr(args, key, 1) != 1:
            raise ValueError("migration supports DP/HSDP; model-parallel layouts need validation")
    if (getattr(args, "use_distributed_optimizer", False)
            and not getattr(args, "use_megatron_fsdp", False)):
        raise ValueError("migration sharded optimizer requires Megatron-FSDP local DTensor state")
    for key in ("tp_comm_overlap",
                "async_save", "enable_ft_package", "lazy_mpu_init", "use_checkpoint_args"):
        if getattr(args, key, False):
            raise ValueError(f"migration v1 does not support {key}")
    if getattr(args, "num_workers", 0) != 0 or getattr(args, "dataloader_type", "single") != "single":
        raise ValueError("migration requires the deterministic single dataloader with num_workers=0")
    if getattr(args, "cuda_graph_impl", "none") != "none":
        raise ValueError("migration v1 does not support CUDA graphs")
    if getattr(args, "virtual_pipeline_model_parallel_size", None) is not None:
        raise ValueError("migration v1 does not support virtual pipeline parallelism")


def training_digest(snapshot) -> str:
    """Compare restored values, independently of pickle storage IDs."""
    import torch

    digest = hashlib.sha256()

    def visit(value):
        if torch.is_tensor(value):
            if callable(getattr(value, "to_local", None)):
                raise ValueError("migration snapshot cannot contain a DeviceMesh")
            digest.update(str((str(value.dtype), tuple(value.shape))).encode())
            data = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
            digest.update(memoryview(data))
        elif dataclasses.is_dataclass(value):
            if isinstance(value, state.SavedDTensorShard):
                if (value.offsets is None or value.sizes is None
                        or tuple(value.local_tensor.shape) != value.sizes):
                    raise ValueError("migration snapshot requires complete local shard metadata")
            for field in dataclasses.fields(value):
                digest.update(field.name.encode())
                visit(getattr(value, field.name))
        elif isinstance(value, dict):
            for key in sorted(value, key=repr):
                digest.update(repr(key).encode())
                visit(value[key])
        elif isinstance(value, (list, tuple)):
            digest.update(str(len(value)).encode())
            for item in value:
                visit(item)
        else:
            digest.update(repr(value).encode())

    # RNG is restored at the first train_step, after startup and dataloader setup.
    visit((snapshot.iteration, snapshot.consumed_train_samples,
           snapshot.model_state_dicts, snapshot.optimizer_state_dict,
           snapshot.opt_param_scheduler_state_dict))
    return digest.hexdigest()


def capture(args, model, optimizer, scheduler):
    import numpy as np
    import torch
    from megatron.core.tensor_parallel.random import get_cuda_rng_tracker

    torch.cuda.synchronize()
    if getattr(args, "use_megatron_fsdp", False):
        migration_state.prepare_model(model)
    snapshot = state.InMemoryTrainingState.capture(
        iteration=args.iteration,
        consumed_train_samples=args.consumed_train_samples,
        num_floating_point_operations_so_far=args.num_floating_point_operations_so_far,
        model=model, optimizer=None if getattr(args, "use_megatron_fsdp", False) else optimizer,
        opt_param_scheduler=scheduler,
    )
    if getattr(args, "use_megatron_fsdp", False):
        snapshot.optimizer_state_dict = migration_state.capture_optimizer(optimizer)
    return {
        "state": snapshot, "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
        "tracker_rng": state._clone_to_cpu(get_cuda_rng_tracker().get_states()),
        "consumed_valid_samples": getattr(args, "consumed_valid_samples", 0),
        "digest": training_digest(snapshot),
    }


def restore_rng(payload):
    import numpy as np
    import torch
    from megatron.core.tensor_parallel.random import get_cuda_rng_tracker

    snapshot = payload["state"]
    random.setstate(payload["python_rng"])
    np.random.set_state(payload["numpy_rng"])
    torch.set_rng_state(snapshot.cpu_rng_state)
    if snapshot.cuda_rng_state is not None:
        torch.cuda.set_rng_state(snapshot.cuda_rng_state)
    get_cuda_rng_tracker().set_states(payload["tracker_rng"])


def install_migration_runtime(*, car_mode=False) -> None:
    import torch
    import torch.distributed as dist
    import megatron.training as public_training
    from megatron.core import parallel_state
    from megatron.core.rerun_state_machine import destroy_rerun_state_machine
    from megatron.training.global_vars import unset_global_variables
    from .runtime import _clear_device_mesh_cache, _destroy_model_parallel_for_recovery
    from .runtime import _discover_training_modules

    modules = _discover_training_modules()
    if len(modules) != 1:
        raise RuntimeError("migration bootstrap needs validation for the installed HCU training adaptor")
    training = modules[0]
    if getattr(training.pretrain, "_ftccl_migration", False):
        return
    root = Path(os.environ["FTCCL_MIGRATION_DIR"])
    plan = migration.MigrationPlan.from_dict(migration.read_json(root / "plan.json"))
    generation = int(os.environ.get("FTCCL_MIGRATION_GENERATION", "0"))
    rank = int(os.environ["RANK"])
    timeout = float(os.environ.get("FTCCL_MIGRATION_TIMEOUT", "600"))
    pending_rng = None
    completed_iteration = plan.iteration if generation else 0
    fault_mode = os.environ.get("FTCCL_MIGRATION_FAULT_MODE") == "1"
    car_decision = None
    if car_mode:
        from .car_control import validate_decision, worker_action
        from .car_session import apply_decision, checkpoint_exit_code, wait_for_commit
        from .car_worker import device_fingerprint, publish_snapshot

        if not fault_mode:
            raise ValueError("CAR requires the supervisor's confirmed-fault protocol")
        if generation:
            car_decision = migration.read_json(root / "car.decision.json")
            validate_decision(car_decision, plan)
            apply_decision(car_decision, plan, rank, sys.argv, os.environ)
            completed_iteration = car_decision["source_iteration"]
    last_callback_at = time.monotonic()
    pretrain_started_at = time.monotonic()
    reconfigure_seconds = 0.0
    watcher = None
    original_pretrain = training.pretrain
    original_setup = training.setup_model_and_optimizer
    original_callback = training.post_training_step_callbacks
    original_step = training.train_step
    callback_signature = inspect.signature(original_callback)

    @functools.wraps(original_setup)
    def setup(*args, **kwargs):
        nonlocal pending_rng, watcher
        training_args = training.get_args()
        validate_args(training_args)
        expected_world = len(car_decision["active_ranks"]) if car_decision else plan.world_size
        if training_args.world_size != expected_world or plan.iteration >= training_args.train_iters:
            raise ValueError("migration requires a matching world and at least one post-migration iteration")
        if generation:
            training_args.load = None
            training_args.pretrained_checkpoint = None
        setup_started = time.monotonic()
        join_seconds = setup_started - pretrain_started_at
        model, optimizer, scheduler = original_setup(*args, **kwargs)
        init_seconds = time.monotonic() - setup_started
        if car_mode and not generation:
            if training_args.iteration >= plan.iteration:
                raise ValueError("CAR snapshot iteration must follow the initial checkpoint progress")
            from .migration_fault import FaultWatcher

            watcher = FaultWatcher(root, plan, rank)
            watcher.start()
            migration.write_json(root / f"ready.{rank}.json", {
                "fingerprint": device_fingerprint(), "topology": topology(training_args),
            })
        if generation:
            source_root = root / f"iteration.{car_decision['source_iteration']}" if car_decision else root
            source_plan = dataclasses.replace(plan, iteration=car_decision["source_iteration"]) if car_decision else plan
            source_topology = car_decision["original_topology"] if car_decision else topology(training_args)
            path = migration.validate_snapshot(source_root, source_plan, rank, source_topology)
            # Private run directory: only load snapshots written by this job.
            load_started = time.monotonic()
            pending_rng = torch.load(path, map_location="cpu", weights_only=False)
            load_seconds = time.monotonic() - load_started
            adapt_started = time.monotonic()
            snapshot = pending_rng["state"]
            sharded = getattr(training_args, "use_megatron_fsdp", False)
            if sharded:
                migration_state.check_model_shards(snapshot, model)
            snapshot.restore(args=training_args, model=model, optimizer=None if sharded else optimizer,
                             opt_param_scheduler=scheduler)
            if sharded:
                migration_state.restore_optimizer(optimizer, snapshot.optimizer_state_dict)
                migration_state.install_model_weights(model)
            training_args.consumed_valid_samples = pending_rng["consumed_valid_samples"]
            restored = capture(training_args, model, optimizer, scheduler)
            if restored["digest"] != pending_rng["digest"]:
                raise RuntimeError(f"restored training state differs from snapshot for rank {rank}")
            record = {
                "rank": rank, "pid": os.getpid(), "generation": generation,
                "iteration": snapshot.iteration, "digest": restored["digest"],
            }
            if car_mode:
                record.update(load_seconds=load_seconds, adapt_seconds=time.monotonic() - adapt_started,
                              init_seconds=init_seconds, join_seconds=join_seconds,
                              reconfigure_seconds=reconfigure_seconds)
            migration.write_json(root / f"restored.{rank}.json", record)
        return model, optimizer, scheduler

    @functools.wraps(original_step)
    def step(*args, **kwargs):
        nonlocal pending_rng
        if watcher is not None and watcher.check():
            raise _Migrate()
        if pending_rng is not None:
            restore_rng(pending_rng)
            pending_rng = None
        if fault_mode:
            migration.write_json(root / f"step.{rank}.json", {
                "rank": rank, "pid": os.getpid(), "generation": generation,
                "iteration": completed_iteration + 1,
            })
        result = original_step(*args, **kwargs)
        if watcher is not None and watcher.check():
            raise _Migrate()
        return result

    @functools.wraps(original_callback)
    def callback(*args, **kwargs):
        nonlocal completed_iteration, watcher, last_callback_at
        if watcher is not None and watcher.check():
            raise _Migrate()
        result = original_callback(*args, **kwargs)
        bound = callback_signature.bind(*args, **kwargs).arguments
        iteration = int(bound["iteration"])
        completed_iteration = iteration
        now = time.monotonic()
        training_seconds = now - last_callback_at
        last_callback_at = now
        if generation:
            progress = {
                "rank": rank, "generation": generation, "iteration": iteration,
                "pid": os.getpid(),
            }
            if car_mode:
                progress.update(training_seconds=training_seconds,
                                topology=topology(training.get_args()),
                                consumed_train_samples=training.get_args().consumed_train_samples)
            migration.write_json(root / f"progress.{rank}.json", progress)
        if car_mode and not generation and iteration >= plan.iteration:
            training_args = training.get_args()
            training_args.iteration = iteration
            payload = capture(training_args, bound["model"], bound["optimizer"], bound["opt_param_scheduler"])
            publish_snapshot(root, plan, rank, payload, topology(training_args), training_seconds, torch.save)
            if not wait_for_commit(root, iteration, timeout):
                raise _Migrate()
            if iteration == plan.iteration:
                migration.write_json(root / f"armed.{rank}.json", {
                    "rank": rank, "pid": os.getpid(), "iteration": iteration, "generation": 0,
                })
            # Recovery generations do not publish snapshots. Measure their
            # training regime without the previous CAR capture/publication wait.
            last_callback_at = time.monotonic()
            return result
        if not generation and iteration == plan.iteration:
            training_args = training.get_args()
            training_args.iteration = iteration
            payload = capture(training_args, bound["model"], bound["optimizer"],
                              bound["opt_param_scheduler"])
            path = root / f"snapshot.{rank}.pt"
            temporary = path.with_suffix(f".tmp.{os.getpid()}")
            with temporary.open("xb") as output:
                torch.save(payload, output)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, path)
            migration.write_json(root / f"snapshot.{rank}.json", {
                "rank": rank, "pid": os.getpid(), "iteration": iteration,
                "world_size": plan.world_size, "topology": topology(training_args),
                "consumed_train_samples": payload["state"].consumed_train_samples,
                "sha256": migration.file_digest(path), "digest": payload["digest"],
            })
            if fault_mode:
                from .migration_fault import FaultWatcher
                migration.wait_json(root / "committed.json", timeout)
                migration.validate_snapshot(root, plan, rank, topology(training_args))
                watcher = FaultWatcher(root, plan, rank)
                watcher.start()
                migration.write_json(root / f"armed.{rank}.json", {
                    "rank": rank, "pid": os.getpid(), "iteration": iteration,
                    "generation": generation,
                })
                return result  # Resume training; a real failure triggers rollback later.
            decision = migration.wait_json(root / "activate.json", timeout)
            if decision != {"generation": plan.generation, "iteration": plan.iteration}:
                raise ValueError("invalid migration activation")
            raise _Migrate()
        return result

    @functools.wraps(original_pretrain)
    def pretrain(*args, **kwargs):
        nonlocal generation, watcher, completed_iteration, car_decision, pretrain_started_at, reconfigure_seconds
        while True:
            pretrain_started_at = time.monotonic()
            current_world = len(car_decision["active_ranks"]) if car_decision else plan.world_size
            store = dist.TCPStore(
                os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"]) + generation * 2,
                current_world, rank == 0,
                timedelta(seconds=timeout), wait_for_workers=False,
            )
            if car_mode and rank == 0 and not generation:
                store.set("car/run_dir", str(root))
            call = inspect.signature(original_pretrain).bind(*args, **kwargs)
            if call.arguments.get("store") is not None or call.arguments.get("inprocess_call_wrapper") is not None:
                raise ValueError("migration owns rendezvous; external restart wrappers are unsupported")
            call.arguments["store"] = dist.PrefixStore(f"migration/{generation}", store)
            try:
                result = original_pretrain(*call.args, **call.kwargs)
                if watcher is not None:
                    watcher.close()
                    watcher = None
                migration.write_json(root / f"complete.{rank}.json", {
                    "rank": rank, "pid": os.getpid(), "generation": generation,
                    "iteration": completed_iteration,
                })
                return result
            except _Migrate:
                pass
            except RuntimeError as exc:
                if (watcher is None or not state.is_recoverable_comm_error(exc)
                        or not watcher.detected.wait(timeout)):
                    raise
            if watcher is not None:
                # The commit-waiting thread may see fault.json before the
                # watcher polls it. Let interruption start before stopping it.
                if not watcher.detected.wait(timeout):
                    watcher.check()
                    raise TimeoutError("migration fault was not detected before recovery")
                watcher.close()
                watcher = None
                decision = migration.wait_json(root / "activate.json", timeout)
                if decision != {"generation": plan.generation, "iteration": plan.iteration}:
                    raise ValueError("invalid fault migration activation")
            if car_mode:
                car_decision = migration.read_json(root / "car.decision.json")
                validate_decision(car_decision, plan)
                action = worker_action(car_decision, rank, 0)
                if action == "restart":
                    raise SystemExit(checkpoint_exit_code)
                if action == "retire":
                    migration.write_json(root / f"retired.{rank}.json", {"rank": rank, "generation": plan.generation})
                    return None
                apply_decision(car_decision, plan, rank, sys.argv, os.environ)
            # The exception traceback has been released; no old model/optimizer
            # frame survives into the next pretrain invocation.
            reconfigure_started = time.monotonic()
            _destroy_model_parallel_for_recovery(parallel_state)
            from torch.distributed.distributed_c10d import _abort_process_group
            _abort_process_group()
            _clear_device_mesh_cache()
            if getattr(training.get_args(), "use_megatron_fsdp", False):
                migration_state.clear_dtensor_cache()
            writer = training.get_tensorboard_writer()
            if writer is not None:
                writer.close()
            destroy_rerun_state_machine()
            unset_global_variables()
            del call, store
            gc.collect()
            torch.cuda.empty_cache()
            reconfigure_seconds = time.monotonic() - reconfigure_started
            generation = plan.generation
            completed_iteration = car_decision["source_iteration"] if car_decision else plan.iteration
            os.environ["FTCCL_MIGRATION_GENERATION"] = str(generation)

    pretrain._ftccl_migration = True
    training.setup_model_and_optimizer = setup
    training.post_training_step_callbacks = callback
    training.train_step = step
    training.pretrain = pretrain
    if public_training.pretrain is original_pretrain:
        public_training.pretrain = pretrain
