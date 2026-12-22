# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
from __future__ import annotations

import atexit
import os
import ctypes
import ctypes.util
import hashlib
import inspect
import json
import sys
import time

from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from . import state
from megatron.core.rerun_state_machine import (
    RerunDataIterator,
    RerunState,
    get_rerun_state_machine,
)


def _call_megatron(function, *args, **kwargs):
    """Call a Megatron API with the optional keywords supported by this version."""
    parameters = inspect.signature(function).parameters
    supported = {key: value for key, value in kwargs.items() if key in parameters}
    return function(*args, **supported)

SUPPORTED_HSDP_RECOVERY_STRATEGIES = {"bypass", "rebuild-comm", "checkpoint"}

def _hsdp_recovery_strategy() -> str:
    strategy = os.environ.get("FTCCL_HSDP_RECOVERY_STRATEGY", "bypass").strip().lower()
    if strategy not in SUPPORTED_HSDP_RECOVERY_STRATEGIES:
        raise RuntimeError("unsupported HSDP recovery strategy " f"{strategy!r}; expected bypass, rebuild-comm, or checkpoint")
    return strategy

def _ensure_executable_hsdp_recovery_strategy() -> str:
    strategy = _hsdp_recovery_strategy()
    if strategy == "rebuild-comm":
        raise RuntimeError(
            "HSDP recovery strategy rebuild-comm is recognized but not implemented"
        )
    return strategy


def apply_recovery_plan_to_args(args: Any, plan: state.ForwardRecoveryPlan, *, new_rank: int) -> None:
    old_data_parallel_size = int(plan.old_data_parallel_size)
    micro_batch_size = int(args.micro_batch_size)
    old_global_batch_size = int(args.global_batch_size)
    denominator = micro_batch_size * old_data_parallel_size
    if old_global_batch_size % denominator:
        raise ValueError("global batch size must preserve an integral microbatch count across recovery")
    num_microbatches = old_global_batch_size // denominator

    args.rank = int(new_rank)
    args.world_size = int(plan.new_world_size)
    args.data_parallel_size = int(plan.new_data_parallel_size)
    args.global_batch_size = (
        micro_batch_size * args.data_parallel_size * num_microbatches
    )
    args.num_distributed_optimizer_instances = int(plan.new_num_distributed_optimizer_instances)
    os.environ["RANK"] = str(args.rank)
    os.environ["WORLD_SIZE"] = str(args.world_size)


@dataclass
class CapturedLoader:
    dataset: Any = None
    consumed_samples: int = 0
    dataloader_type: str = "single"


class RuntimeState:
    def __init__(self) -> None:
        self.installed = False
        self.last_applied_generation = 0
        self.last_logged_grad_compensation_generation = 0
        self.train_loader = CapturedLoader()
        self.original_build_pretraining_data_loader = None

    def apply_effective_training_args(self) -> None:
        try:
            from megatron.training import get_args

            args = get_args()
            state.ensure_hsdp_request_plan(args)
        except Exception as exc:
            state.log(f"failed to prepare HSDP bypass request: {exc!r}", level=0)
            raise

        view = state.current_view()
        if not view.active or view.generation == self.last_applied_generation:
            return

        try:
            from megatron.core.num_microbatches_calculator import (
                reconfigure_num_microbatches_calculator,
                update_num_microbatches,
            )

            old_dp = getattr(args, "data_parallel_size", None)
            old_gbs = getattr(args, "global_batch_size", None)

            args.data_parallel_size = view.survivor_count
            new_gbs = state.after_bypass_global_batch_size()
            if new_gbs is not None:
                args.global_batch_size = new_gbs

            reconfigure_num_microbatches_calculator(
                args.rank,
                args.rampup_batch_size,
                args.global_batch_size,
                args.micro_batch_size,
                args.data_parallel_size,
                args.decrease_batch_size_if_needed,
            )
            update_num_microbatches(args.consumed_train_samples, consistency_check=False)
            state.log(
                "activated survivor training view "
                f"generation={view.generation} failed_rank={view.failed_rank} "
                f"survivors={list(view.survivor_ranks)} "
                f"dp_size {old_dp}->{args.data_parallel_size} "
                f"global_batch_size {old_gbs}->{args.global_batch_size}"
            )
            self.last_applied_generation = view.generation
        except Exception as exc:
            state.log(f"failed to apply survivor training args: {exc!r}", level=0)
            raise

    def apply_gradient_compensation(self, model: Any, optimizer: Any, iteration: Any) -> None:
        view = state.current_view()
        if not view.active or view.is_victim or view.survivor_rank is None:
            return

        scale = state.grad_compensation_scale(view)
        strategy = state.grad_compensation_strategy()
        if scale == 1.0:
            if self.last_logged_grad_compensation_generation != view.generation:
                state.log(
                    "gradient compensation strategy "
                    f"generation={view.generation} strategy={strategy} scale=1.0"
                )
                self.last_logged_grad_compensation_generation = view.generation
            return

        tensors = []
        seen_tensors = set()
        seen_params = set()

        def add_tensor(tensor: Any) -> None:
            if tensor is None:
                return
            tensor_id = id(tensor)
            if tensor_id in seen_tensors:
                return
            if not hasattr(tensor, "mul_"):
                return
            seen_tensors.add(tensor_id)
            tensors.append(tensor)

        def add_param(param: Any) -> None:
            param_id = id(param)
            if param_id in seen_params:
                return
            seen_params.add(param_id)
            add_tensor(getattr(param, "main_grad", None))
            add_tensor(getattr(param, "grad", None))

        chunks = model if isinstance(model, (list, tuple)) else [model]
        for chunk in chunks:
            if hasattr(chunk, "parameters"):
                for param in chunk.parameters():
                    add_param(param)

        if hasattr(optimizer, "get_parameters"):
            for param in optimizer.get_parameters():
                add_param(param)
        elif hasattr(optimizer, "param_groups"):
            for group in optimizer.param_groups:
                for param in group.get("params", []):
                    add_param(param)

        try:
            import torch

            with torch.no_grad():
                for tensor in tensors:
                    tensor.mul_(scale)
        except Exception as exc:
            state.log(f"failed to apply gradient compensation: {exc!r}", level=0)
            raise

        iter_value = -1 if iteration is None else int(iteration)
        state.touch_marker(
            f"grad_compensation.{state.global_rank()}.{view.generation}.{iter_value}",
            (
                f"rank={state.global_rank()} generation={view.generation} "
                f"iteration={iter_value} strategy={strategy} scale={scale} tensors={len(tensors)}\n"
            ),
        )
        state.log(
            "applied gradient compensation "
            f"generation={view.generation} iteration={iter_value} "
            f"strategy={strategy} scale={scale:.8g} tensors={len(tensors)}"
        )


RUNTIME = RuntimeState()


class FaultTolerantDataIterator(RerunDataIterator):
    """A small iterator proxy that can rebuild its inner dataloader after bypass."""

    def __init__(self, original_iterator: Any, runtime: RuntimeState) -> None:
        super().__init__(original_iterator)
        self._runtime = runtime
        self._rebuilt_generation = 0
        self._capture_microbatches = False

    def _maybe_rebuild(self) -> None:
        view = state.current_view()
        if not view.active or self._rebuilt_generation == view.generation:
            return
        if view.is_victim and state.victim_data_mode() == "keep":
            state.log(
                f"victim keeps original data iterator generation={view.generation} "
                f"failed_rank={view.failed_rank}",
            )
            self._rebuilt_generation = view.generation
            return
        if self._runtime.original_build_pretraining_data_loader is None:
            state.log("cannot rebuild dataloader: original builder missing", level=0)
            self._rebuilt_generation = view.generation
            return
        if self._runtime.train_loader.dataset is None:
            state.log("cannot rebuild dataloader: train dataset missing", level=0)
            self._rebuilt_generation = view.generation
            return

        from megatron.training import get_args

        args = get_args()
        self._runtime.apply_effective_training_args()
        dataloader = self._runtime.original_build_pretraining_data_loader(
            self._runtime.train_loader.dataset,
            args.consumed_train_samples,
        )
        self.iterable = iter(dataloader)
        self.saved_microbatches.clear()
        self.replaying = False
        self.replay_pos = 0
        self._rebuilt_generation = view.generation
        state.log(
            "dataloader rebuilt "
            f"generation={view.generation} dp_rank={view.survivor_rank} "
            f"dp_size={view.survivor_count} consumed_samples={args.consumed_train_samples}"
        )

    def __next__(self):
        self._maybe_rebuild()
        if self.replaying:
            return super().__next__()
        batch = next(self.iterable)
        if self._capture_microbatches:
            self.saved_microbatches.append(batch)
        return batch

    def begin_iteration(self) -> None:
        self.saved_microbatches.clear()
        self.replaying = False
        self.replay_pos = 0
        self._capture_microbatches = True

    def finish_iteration(self) -> None:
        self._capture_microbatches = False
        self.saved_microbatches.clear()
        self.replaying = False
        self.replay_pos = 0

    def rollback_for_fault(self) -> None:
        view = state.current_view()
        if view.active:
            self._rebuilt_generation = 0
            self.saved_microbatches.clear()
            self.replaying = False
            self.replay_pos = 0
            self._maybe_rebuild()
            return
        if self.saved_microbatches:
            self.rewind()


class _RestartHsdpTraining(Exception):
    pass


class _InactiveHsdpTraining(Exception):
    pass


@dataclass
class _HsdpRuntimeState:
    installed: bool = False
    training_module: Any = None
    training_modules: tuple[Any, ...] = ()
    model_provider_func: Any = None
    model_type: Any = None
    checkpointing_context: Any = None
    dataset_provider: Any = None
    original_setup_model_and_optimizer: Any = None
    original_build_data_iterators: Any = None
    original_train: Any = None
    original_train_step: Any = None
    original_post_training_step_callbacks: Any = None


HSDP_RUNTIME = _HsdpRuntimeState()


def _discover_training_modules() -> tuple[Any, ...]:
    import megatron.training.training as megatron_training

    modules = [megatron_training]
    try:
        import dcu_megatron.training.training as dcu_training
    except Exception:
        dcu_training = None

    if dcu_training is not None and dcu_training not in modules:
        # The HCU adaptor forwards Megatron training calls to this module.
        # Make it primary so recovery wraps the function body that actually runs.
        modules.insert(0, dcu_training)
    return tuple(modules)


def _patch_training_modules(attribute: str, value: Any) -> None:
    modules = HSDP_RUNTIME.training_modules
    if not modules and HSDP_RUNTIME.training_module is not None:
        modules = (HSDP_RUNTIME.training_module,)
    for module in modules:
        if hasattr(module, attribute):
            setattr(module, attribute, value)


def _validate_training_completion(result, *, target_iteration: int) -> int:
    completed_iteration = int(result[0])
    if completed_iteration < target_iteration:
        raise RuntimeError(
            "Megatron training returned at iteration "
            f"{completed_iteration} before target {target_iteration}"
        )
    return completed_iteration


def _validate_hsdp_topology(args) -> None:
    if not getattr(args, "use_megatron_fsdp", False):
        raise ValueError("HSDP recovery requires --use-megatron-fsdp")
    if getattr(args, "virtual_pipeline_model_parallel_size", None) is not None:
        raise ValueError("HSDP recovery does not support virtual pipeline parallelism")
    if getattr(args, "pipeline_model_parallel_size", 1) <= 1:
        return
    ep = getattr(args, "expert_model_parallel_size", 1)
    cp = getattr(args, "context_parallel_size", 1)
    mapped = getattr(args, "use_tp_pp_dp_mapping", False)
    if ep > 1 or cp > 1:
        if mapped:
            raise ValueError(
                "HSDP recovery with PP and EP/CP requires Megatron pp-last rank ordering"
            )
        return
    if not mapped:
        raise ValueError(
            "HSDP recovery with PP requires --use-tp-pp-dp-mapping when EP=CP=1"
        )


def _install_pp_fsdp_mesh_adapter() -> None:
    from megatron.core.distributed.fsdp import mcore_fsdp_adapter as fsdp_adapter

    if getattr(fsdp_adapter, "_ftccl_hsdp_pp_mesh_adapter", False):
        return

    original_hsdp = fsdp_adapter._get_hsdp_tp_mesh
    original_dp = fsdp_adapter._get_dp_tp_mesh

    def _call_mesh_helper(function, *groups, ep_size=1):
        parameters = inspect.signature(function).parameters
        if "ep_size" in parameters:
            return function(*groups, ep_size=ep_size)
        if len(parameters) > len(groups):
            return function(*groups, ep_size)
        return function(*groups)

    def hsdp_mesh(outer_group, dp_cp_group, tp_group, ep_size=1):
        from megatron.core import parallel_state

        import torch
        import torch.distributed as dist

        try:
            pp_size = parallel_state.get_pipeline_model_parallel_world_size()
        except AssertionError:
            pp_size = 1
        if pp_size <= 1:
            return _call_mesh_helper(original_hsdp, outer_group, dp_cp_group, tp_group, ep_size=ep_size)

        rank = dist.get_rank()
        outer_ranks = list(dist.get_process_group_ranks(outer_group))
        fsdp_ranks = list(dist.get_process_group_ranks(dp_cp_group))
        tp_ranks = list(dist.get_process_group_ranks(tp_group))
        if rank not in outer_ranks or rank not in fsdp_ranks or rank not in tp_ranks:
            raise RuntimeError(
                "rank missing from PP-aware HSDP mesh groups: "
                f"rank={rank}, outer={outer_ranks}, fsdp={fsdp_ranks}, tp={tp_ranks}"
            )
        world_size = dist.get_world_size()
        mesh_values = []
        for outer_rank in outer_ranks:
            rows = []
            for fsdp_rank in fsdp_ranks:
                candidate = rank + (outer_rank - rank) + (fsdp_rank - rank)
                if candidate < 0 or candidate >= world_size:
                    raise RuntimeError(
                        f"invalid PP-aware HSDP mesh rank {candidate}/{world_size}"
                    )
                rows.append([candidate])
            mesh_values.append(rows)
        flat = [item for outer in mesh_values for row in outer for item in row]
        if len(flat) != len(set(flat)):
            raise RuntimeError(f"PP-aware HSDP mesh has duplicate ranks: {mesh_values}")
        mesh = torch.tensor(mesh_values, dtype=torch.long)
        fsdp_adapter._check_mesh_ranks_and_group_ranks_are_consistent(
            mesh.permute(0, 2, 1).reshape(-1, len(fsdp_ranks)), fsdp_ranks
        )
        fsdp_adapter._check_mesh_ranks_and_group_ranks_are_consistent(
            mesh.reshape(-1, 1), [rank]
        )
        fsdp_adapter._check_mesh_ranks_and_group_ranks_are_consistent(
            mesh.permute(1, 2, 0).reshape(-1, len(outer_ranks)), outer_ranks
        )
        return mesh

    def dp_mesh(dp_cp_group, tp_group, ep_size=1):
        from megatron.core import parallel_state

        import torch
        import torch.distributed as dist

        try:
            pp_size = parallel_state.get_pipeline_model_parallel_world_size()
        except AssertionError:
            pp_size = 1
        if pp_size <= 1:
            return _call_mesh_helper(original_dp, dp_cp_group, tp_group, ep_size=ep_size)
        rank = dist.get_rank()
        dp_ranks = list(dist.get_process_group_ranks(dp_cp_group))
        tp_ranks = (
            list(dist.get_process_group_ranks(tp_group)) if tp_group is not None else [rank]
        )
        if rank not in dp_ranks or rank not in tp_ranks:
            raise RuntimeError(
                "rank missing from PP-aware DP mesh groups: "
                f"rank={rank}, dp={dp_ranks}, tp={tp_ranks}"
            )
        mesh = torch.tensor([[candidate] for candidate in dp_ranks], dtype=torch.long)
        fsdp_adapter._check_mesh_ranks_and_group_ranks_are_consistent(
            mesh.T.reshape(-1, len(dp_ranks)), dp_ranks
        )
        fsdp_adapter._check_mesh_ranks_and_group_ranks_are_consistent(
            mesh.reshape(-1, 1), [rank]
        )
        return mesh

    fsdp_adapter._ftccl_hsdp_original_get_hsdp_tp_mesh = original_hsdp
    fsdp_adapter._ftccl_hsdp_original_get_dp_tp_mesh = original_dp
    fsdp_adapter._get_hsdp_tp_mesh = hsdp_mesh
    fsdp_adapter._get_dp_tp_mesh = dp_mesh
    fsdp_adapter._ftccl_hsdp_pp_mesh_adapter = True


def _find_fccl_library() -> str | None:
    explicit = os.environ.get("FTCCL_BACKEND_LIBRARY") or os.environ.get("FTCCL_FCCL_LIBRARY")
    if explicit:
        return explicit
    return ctypes.util.find_library("nccl")


def _resolve_fccl_bypass(lib):
    for symbol in ("fcclBypassReplicaAllReduce", "fcclBypassFailedRanks"):
        try:
            return getattr(lib, symbol), symbol
        except AttributeError:
            continue
    raise AttributeError("missing fcclBypassReplicaAllReduce")


def _bypass_fccl_plan(plan: state.ForwardRecoveryPlan, is_active: bool) -> None:
    if not is_active:
        return

    library = _find_fccl_library()
    if not library:
        raise RuntimeError("cannot bypass HSDP communicator: FCCL library not found")
    try:
        lib = ctypes.CDLL(library)
        bypass, bypass_name = _resolve_fccl_bypass(lib)
    except (AttributeError, OSError) as exc:
        raise RuntimeError(f"cannot resolve FCCL HSDP bypass: {exc}") from exc

    active_ranks = tuple(plan.active_ranks)
    active_arg = (ctypes.c_int * len(active_ranks))(*active_ranks)
    bypass.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    bypass.restype = ctypes.c_int
    result = bypass(
        plan.generation,
        plan.old_world_size,
        len(active_ranks),
        active_arg,
    )
    if result != 0:
        raise RuntimeError(
            "FCCL replica all-reduce bypass failed: "
            f"generation={plan.generation}, parent_nranks={plan.old_world_size}, "
            f"survivors={list(active_ranks)}, symbol={bypass_name}, result={result}"
        )


def _register_fccl_plan(plan: state.FcclReplicaAllReducePlan, activation_file: str) -> None:
    library = _find_fccl_library()
    if not library:
        raise RuntimeError("cannot register HSDP bypass plan: FCCL library not found")
    lib = ctypes.CDLL(library)
    try:
        register = lib.fcclRegisterReplicaAllReducePlanForRanks
    except AttributeError as exc:
        raise RuntimeError(
            "FCCL lacks fcclRegisterReplicaAllReducePlanForRanks"
        ) from exc

    parents = tuple(plan.parent_ranks)
    survivors = tuple(plan.survivor_ranks)
    parent_arg = (ctypes.c_int * len(parents))(*parents)
    survivor_arg = (ctypes.c_int * len(survivors))(*survivors)
    register.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_char_p,
    ]
    register.restype = ctypes.c_int
    result = register(
        plan.generation,
        len(parents),
        parent_arg,
        len(survivors),
        survivor_arg,
        activation_file.encode("utf-8"),
    )
    if result != 0:
        raise RuntimeError(
            "FCCL HSDP plan registration failed: "
            f"generation={plan.generation}, parents={parents}, survivors={survivors}, "
            f"result={result}"
        )


def _build_runtime_fccl_plans(
    plan: state.ForwardRecoveryPlan,
) -> tuple[state.FcclReplicaAllReducePlan, ...]:
    global_plan = state.build_fccl_replica_all_reduce_plan(
        plan,
        parent_ranks=range(plan.old_world_size),
    )
    if global_plan is None:
        raise RuntimeError("global FCCL recovery plan does not contain failed ranks")
    return (global_plan,)


def _bind_next_hsdp_collective() -> None:
    process = ctypes.CDLL(None)
    try:
        bind = process.ftcclHsdpBindNextCollective
    except AttributeError as exc:
        raise RuntimeError(
            "FTCCL middleware lacks ftcclHsdpBindNextCollective"
        ) from exc
    bind.argtypes = []
    bind.restype = ctypes.c_int
    result = bind()
    if result != 0:
        raise RuntimeError(f"failed to arm HSDP outer communicator binding: result={result}")


def _reset_bound_hsdp_collectives() -> None:
    process = ctypes.CDLL(None)
    try:
        reset = process.ftcclHsdpResetBoundCollectives
    except AttributeError as exc:
        raise RuntimeError(
            "FTCCL middleware lacks ftcclHsdpResetBoundCollectives"
        ) from exc
    reset.argtypes = []
    reset.restype = ctypes.c_int
    result = reset()
    if result != 0:
        raise RuntimeError(f"failed to reset HSDP communicator bindings: result={result}")


def _shutdown_hsdp_distributed_runtime() -> None:
    import os
    import torch.distributed as dist
    from megatron.core import parallel_state

    if os.environ.get("FTCCL_HSDP_ATEXIT_CLEANUP") != "1":
        return
    _reset_bound_hsdp_collectives()
    _destroy_model_parallel_for_recovery(parallel_state)
    if os.environ.get("FTCCL_HSDP_DESTROY_PG_AT_EXIT") == "1" and dist.is_initialized():
        dist.destroy_process_group()


def _destroy_model_parallel_for_recovery(parallel_state) -> None:
    def clear_module(module) -> None:
        # Do not destroy Megatron subgroups one by one during failure recovery.
        # Some groups may still reference failed ranks, and c10d subgroup teardown
        # can block there. The default PG is torn down after these registries are
        # cleared, then all model-parallel groups are rebuilt from scratch.
        # Avoid destroy_model_parallel() in recovery: it can touch c10d groups
        # that still include failed ranks. Clearing state below is sufficient
        # because initialize_model_parallel rebuilds all groups from scratch.
        for registry_name in ("PARALLEL_GROUP_RANKS_MAP", "_GROUP_MAP", "_COMM_LOGS"):
            registry = getattr(module, registry_name, None)
            if hasattr(registry, "clear"):
                registry.clear()
        if hasattr(module, "_GLOBAL_MEMORY_BUFFER"):
            module._GLOBAL_MEMORY_BUFFER = None
        for name in dir(module):
            if name in {
                "PARALLEL_GROUP_RANKS_MAP",
                "_GROUP_MAP",
                "_COMM_LOGS",
                "_GROUP_NAME_DICT",
                "_FUNC_NAME_DICT",
            }:
                continue
            if name == "_global_process_group_list" or "GROUP" in name or name.endswith("_RANKS"):
                if name.startswith("__"):
                    continue
                setattr(module, name, None)

    clear_module(parallel_state)
    try:
        import dcu_megatron.core.parallel_state as dcu_parallel_state
    except Exception:
        dcu_parallel_state = None
    if dcu_parallel_state is not None and dcu_parallel_state is not parallel_state:
        clear_module(dcu_parallel_state)
    if dcu_parallel_state is not None and hasattr(dcu_parallel_state, "_LM_HEAD_MODEL_PARALLEL_GROUP"):
        dcu_parallel_state._LM_HEAD_MODEL_PARALLEL_GROUP = None


def _hsdp_recovery_groups(args, parallel_state) -> tuple[tuple[str, Any], ...]:
    if getattr(args, "num_distributed_optimizer_instances", 1) <= 1:
        return ()

    groups = [
        (
            "dense_full",
            parallel_state.get_data_parallel_group(
                with_context_parallel=True,
                partial_data_parallel=False,
            ),
        ),
        (
            "dense_inner",
            parallel_state.get_data_parallel_group(
                with_context_parallel=True,
                partial_data_parallel=True,
            ),
        ),
        (
            "outer",
            parallel_state.get_inter_distributed_optimizer_instance_group(
                check_initialized=False
            ),
        ),
    ]
    if getattr(args, "num_experts", None) is not None:
        groups.extend(
            [
                (
                    "expert_full",
                    parallel_state.get_expert_data_parallel_group(
                        check_initialized=False,
                        partial_expert_data_parallel=False,
                    ),
                ),
                (
                    "expert_inner",
                    parallel_state.get_expert_data_parallel_group(
                        check_initialized=False,
                        partial_expert_data_parallel=True,
                    ),
                ),
            ]
        )

    unique_groups = []
    seen = set()
    for label, group in groups:
        if group is None or id(group) in seen:
            continue
        seen.add(id(group))
        unique_groups.append((label, group))
    return tuple(unique_groups)


def _reset_rerun_state_machine_for_recovery(iteration: int) -> None:
    machine = get_rerun_state_machine()
    machine.state = RerunState.NOT_RUNNING_YET
    machine.current_iteration = int(iteration)
    machine.rerun_requested = False
    machine.checkpoint_requested = False
    machine.restart_again_requested = False
    machine.continue_requested = False
    machine.saved_state = None
    machine.data_iterator_checkpoints = None
    machine.failed_validation_call = None
    machine.initial_result = None
    machine.injected_result = None
    machine.saved_results.clear()
    machine.validation_counts.clear()
    machine.suspicious_node = None
    machine.suspicious_device = None


def _reset_interrupted_megatron_timers(training_module: Any) -> None:
    """Clear timers that may be left started by an interrupted iteration."""
    try:
        timers = training_module.get_timers()
    except Exception:
        return

    # These timers are started inside the Megatron train loop and can be left
    # active if a real kill interrupts the iteration or checkpoint save path.
    for timer_name in (
        "interval-time",
        "save-checkpoint",
        "save-checkpoint-non-persistent",
    ):
        try:
            timer = timers(timer_name, log_level=0)
        except Exception:
            continue
        if getattr(timer, "_started", False):
            timer.reset()
            state.log(f"reset interrupted Megatron timer {timer_name}")


def _acknowledge_hsdp_recovery(generation: int) -> None:
    process = ctypes.CDLL(None)
    try:
        acknowledge = process.ftcclHsdpAcknowledgeRecovery
    except AttributeError as exc:
        raise RuntimeError(
            "FTCCL middleware lacks ftcclHsdpAcknowledgeRecovery"
        ) from exc
    acknowledge.argtypes = [ctypes.c_int]
    acknowledge.restype = ctypes.c_int
    result = acknowledge(generation)
    if result != 0:
        raise RuntimeError(
            "failed to acknowledge HSDP host interrupt: "
            f"generation={generation}, result={result}"
        )


def _warmup_recovery_communicators(args) -> None:
    from megatron.core import parallel_state

    import torch
    import torch.distributed as dist

    device = torch.device("cuda", torch.cuda.current_device())
    token = torch.zeros(1, device=device)
    dist.all_reduce(token)
    _reset_bound_hsdp_collectives()
    for label, group in _hsdp_recovery_groups(args, parallel_state):
        if dist.get_world_size(group=group) <= 1:
            continue
        ranks = tuple(dist.get_process_group_ranks(group))
        state.log(f"binding HSDP communicator label={label} ranks={ranks}")
        _bind_next_hsdp_collective()
        dist.all_reduce(token, group=group)
    torch.cuda.synchronize()


def _topology_hash(args, current_to_original: tuple[int, ...]) -> str:
    topology = {
        "world_size": int(args.world_size),
        "current_to_original": list(current_to_original),
        "tp": int(args.tensor_model_parallel_size),
        "pp": int(args.pipeline_model_parallel_size),
        "cp": int(args.context_parallel_size),
        "ep": int(args.expert_model_parallel_size),
        "expert_tp": int(
            getattr(args, "expert_tensor_parallel_size", None)
            or args.tensor_model_parallel_size
        ),
        "outer": int(args.num_distributed_optimizer_instances),
    }
    payload = json.dumps(topology, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _clear_device_mesh_cache() -> None:
    try:
        from torch.distributed.device_mesh import _mesh_resources
    except ImportError:
        return
    for name in (
        "mesh_stack",
        "child_to_root_mapping",
        "mesh_dim_group_options",
        "root_to_flatten_mapping",
        "flatten_name_to_root_dims",
    ):
        value = getattr(_mesh_resources, name, None)
        if value is not None:
            value.clear()


class HsdpRecoveryManager:
    def __init__(
        self,
        *,
        args,
        rebuild_training_objects,
        rebuild_data_iterators,
        refresh_training_hooks,
    ) -> None:
        self.args = args
        self.rebuild_training_objects = rebuild_training_objects
        self.rebuild_data_iterators = rebuild_data_iterators
        self.refresh_training_hooks = refresh_training_hooks
        self.generation = 0
        self.pending_plan = None
        self.recovering_generation = None
        self.recovery_enabled = False
        self.finished_generations = []
        self.request_poll_index = 0
        self.ready_request_decision_done = False
        self.original_rank = int(args.rank)
        self.original_world_size = int(args.world_size)
        self.current_to_original = tuple(range(args.world_size))
        self.iteration_durations = []
        self.last_iteration_completed_at = time.monotonic()
        timeout_seconds = max(
            300,
            int(getattr(args, "distributed_timeout_minutes", 10) * 60),
        )
        self.control_plane = state.HsdpControlPlane(
            rank=self.original_rank,
            world_size=self.original_world_size,
            timeout_seconds=timeout_seconds,
        )
        _warmup_recovery_communicators(args)
        self.control_plane.barrier(
            "hsdp_recovery/initial_warmup",
            tuple(range(self.original_world_size)),
        )
        state.log("HSDP communicator warmup complete; waiting for a complete iteration")

    def _control_ranks(self, current_ranks) -> tuple[int, ...]:
        return tuple(self.current_to_original[rank] for rank in current_ranks)

    def _request(self) -> dict | None:
        request_path = state.bypass_dir() / "bypass_request.json"
        if not request_path.exists():
            return None
        request = json.loads(request_path.read_text())
        generation = int(request.get("generation", 0))
        if generation <= self.generation:
            return None
        return request

    def mark_iteration_complete(self, *, now: float | None = None) -> None:
        if self.recovery_enabled:
            return
        completed_at = time.monotonic() if now is None else float(now)
        duration = completed_at - self.last_iteration_completed_at
        self.last_iteration_completed_at = completed_at
        if duration <= 0:
            raise RuntimeError(f"invalid HSDP iteration duration {duration}")
        self.iteration_durations.append(duration)
        self.iteration_durations = self.iteration_durations[-3:]
        if len(self.iteration_durations) < 3:
            return
        participants = self._control_ranks(tuple(range(self.args.world_size)))
        self.control_plane.barrier(
            f"hsdp_recovery/{self.generation}/state_ready",
            participants,
        )
        self.recovery_enabled = True
        if self.original_rank == 0:
            state.touch_marker(
                "middleware_ready",
                json.dumps(
                    {
                        "generation": self.generation,
                        "world_size": self.args.world_size,
                        "iteration_durations": self.iteration_durations,
                        "topology_hash": _topology_hash(
                            self.args, self.current_to_original
                        ),
                    },
                    sort_keys=True,
                )
                + "\n",
            )
        state.log(
            f"HSDP recovery ready after complete iteration generation={self.generation}"
        )
        # A supervisor may publish the logical replica request before the first
        # recoverable checkpoint is armed. Consume it immediately when the
        # checkpoint becomes ready so short validation runs still inject a real
        # failure instead of finishing normally.
        self.prepare_pending_request()

    def prepare_pending_request(self) -> state.ForwardRecoveryPlan | None:
        if self.pending_plan is not None:
            return self.pending_plan
        if not self.recovery_enabled:
            return None

        participants = self._control_ranks(tuple(range(self.args.world_size)))

        if not self.ready_request_decision_done:
            decision_key = (
                f"hsdp_recovery/{self.generation}/"
                f"request_decision/{self.request_poll_index}"
            )
            if self.args.rank == 0:
                request = self._request()
                decision_generation = 0
                if request is not None:
                    generation = int(request["generation"])
                    state.log(f"preparing HSDP canonical plan generation={generation}")
                    failed_ranks = state.ensure_hsdp_request_plan(
                        self.args,
                        current_to_original=self.current_to_original,
                    )
                    if not failed_ranks:
                        raise RuntimeError("logical HSDP request did not produce failed ranks")
                    plan = state.build_forward_recovery_plan(
                        generation=generation,
                        world_size=self.args.world_size,
                        failed_ranks=failed_ranks,
                        tensor_model_parallel_size=self.args.tensor_model_parallel_size,
                        pipeline_model_parallel_size=self.args.pipeline_model_parallel_size,
                        context_parallel_size=self.args.context_parallel_size,
                        expert_model_parallel_size=self.args.expert_model_parallel_size,
                        expert_tensor_parallel_size=getattr(
                            self.args, "expert_tensor_parallel_size", None
                        ),
                        num_distributed_optimizer_instances=(
                            self.args.num_distributed_optimizer_instances
                        ),
                        use_tp_pp_dp_mapping=self.args.use_tp_pp_dp_mapping,
                    )
                    self.control_plane.publish_plan(plan)
                    decision_generation = generation
                    state.log(f"published HSDP canonical plan generation={generation}")
                self.control_plane.store.set(decision_key, str(decision_generation))
            generation = int(self.control_plane.store.get(decision_key).decode("utf-8"))
            self.request_poll_index += 1
            if generation <= self.generation:
                return None
            self.ready_request_decision_done = True
        else:
            try:
                generation = self.control_plane.pending_plan_generation(self.generation)
            except Exception as exc:
                if state.is_recoverable_comm_error(exc) and not state.marker_exists("trigger"):
                    state.log(
                        "control-plane request poll ended during no-kill shutdown; "
                        f"treating as no pending request: {exc!r}"
                    )
                    return None
                raise
            if generation is None:
                return None

        plan = self.control_plane.wait_plan(generation)
        state.log(f"received HSDP canonical plan generation={generation}")
        activation_file = str(state.bypass_dir() / "trigger")
        fccl_plans = _build_runtime_fccl_plans(plan)
        for fccl_plan in fccl_plans:
            _register_fccl_plan(fccl_plan, activation_file)
        participants = self._control_ranks(tuple(range(self.args.world_size)))
        self.control_plane.barrier(
            f"hsdp_recovery/{generation}/registered",
            participants,
        )
        state.log(f"registered HSDP FCCL plans generation={generation}")
        if self.original_rank == 0:
            request = json.loads(
                (state.bypass_dir() / "bypass_request.json").read_text()
            )
            state.touch_marker(
                f"recovery_armed.{generation}",
                json.dumps(
                    {
                        "generation": generation,
                        "world_size": plan.old_world_size,
                        "logical_replica": request.get("logical_replica"),
                        "failed_ranks": list(plan.failed_ranks),
                        "physical_failed_ranks": request.get(
                            "physical_failed_ranks", []
                        ),
                        "iteration_durations": self.iteration_durations,
                        "topology_hash": _topology_hash(
                            self.args, self.current_to_original
                        ),
                    },
                    sort_keys=True,
                )
                + "\n",
            )
        self.pending_plan = plan
        return plan

    def has_triggered_request(self) -> bool:
        plan = self.prepare_pending_request()
        if plan is None or not state.marker_exists("trigger"):
            return False
        return True

    def recover(
        self,
        *,
        recovery_state: state.InMemoryTrainingState,
        model,
        optimizer,
        opt_param_scheduler,
        force: bool = False,
    ):
        import torch
        import torch.distributed as dist
        from megatron.core import parallel_state

        plan = self.prepare_pending_request()
        if plan is None or (not force and not state.marker_exists("trigger")):
            return None
        if self.recovering_generation == plan.generation:
            state.log(
                f"HSDP generation={plan.generation} recovery already in progress; "
                "ignoring duplicate recoverable error"
            )
            return None
        strategy = _ensure_executable_hsdp_recovery_strategy()
        state.log(f"HSDP generation={plan.generation} recovery strategy={strategy}")
        self.recovering_generation = plan.generation
        self.recovery_enabled = False
        current_rank = int(self.args.rank)
        is_active = plan.is_active(current_rank)
        active_control_ranks = self._control_ranks(plan.active_ranks)
        state.log(
            f"HSDP generation={plan.generation} shrinking "
            f"{plan.old_world_size}->{plan.new_world_size} "
            f"failed={list(plan.failed_ranks)}"
        )

        state.log(f"HSDP generation={plan.generation} acknowledge host interrupt")
        _acknowledge_hsdp_recovery(plan.generation)
        state.log(f"HSDP generation={plan.generation} global FCCL bypass begin")
        _bypass_fccl_plan(plan, is_active)
        state.log(f"HSDP generation={plan.generation} global FCCL bypass done")
        state.log(f"HSDP generation={plan.generation} cuda synchronize begin")
        torch.cuda.synchronize()
        state.log(f"HSDP generation={plan.generation} cuda synchronize done")
        state.log(f"HSDP generation={plan.generation} abort process groups begin")
        _destroy_model_parallel_for_recovery(parallel_state)
        if dist.is_initialized():
            from torch.distributed.distributed_c10d import _abort_process_group

            _abort_process_group()
        _clear_device_mesh_cache()
        state.log(f"HSDP generation={plan.generation} abort process groups done")
        self.control_plane.barrier(
            f"hsdp_recovery/{plan.generation}/destroyed_pg",
            active_control_ranks,
        )

        if not is_active:
            self.control_plane.wait_signal(
                f"hsdp_recovery/{plan.generation}/finished"
            )
            self.recovering_generation = None
            return False

        new_rank = plan.new_rank(current_rank)
        apply_recovery_plan_to_args(self.args, plan, new_rank=new_rank)
        state.log(f"HSDP generation={plan.generation} init training process group begin")
        self._init_training_process_group(plan, new_rank)
        state.log(f"HSDP generation={plan.generation} init training process group done")
        self._rebuild_microbatch_calculator()
        state.log(f"HSDP generation={plan.generation} rebuild model optimizer scheduler begin")
        new_model, new_optimizer, new_scheduler = self.rebuild_training_objects()
        state.log(f"HSDP generation={plan.generation} rebuild model optimizer scheduler done")
        state.log(f"HSDP generation={plan.generation} restore training state begin")
        if strategy == "checkpoint":
            if int(getattr(self.args, "context_parallel_size", 1)) > 1:
                state.log(
                    "HSDP checkpoint recovery with CP>1 is reserved for future validation; "
                    "current test coverage is 1111 only"
                )
            state.log(
                f"HSDP generation={plan.generation} checkpoint state loaded by Megatron "
                f"iteration={self.args.iteration} load={self.args.load}"
            )
        else:
            recovery_state.restore(
                args=self.args,
                model=new_model,
                optimizer=new_optimizer,
                opt_param_scheduler=new_scheduler,
            )
        state.log(f"HSDP generation={plan.generation} restore training state done")
        _reset_rerun_state_machine_for_recovery(self.args.iteration)
        self.refresh_training_hooks(new_model, new_optimizer)
        state.log(f"HSDP generation={plan.generation} rebuild dataloaders begin")
        train_iter, valid_iter, test_iter = self.rebuild_data_iterators()
        state.log(f"HSDP generation={plan.generation} rebuild dataloaders done")
        state.log(f"HSDP generation={plan.generation} warmup recovery communicators begin")
        _warmup_recovery_communicators(self.args)
        state.log(f"HSDP generation={plan.generation} warmup recovery communicators done")
        self.control_plane.barrier(
            f"hsdp_recovery/{plan.generation}/resumed",
            active_control_ranks,
        )
        self.current_to_original = tuple(
            self.current_to_original[rank] for rank in plan.active_ranks
        )
        self.generation = plan.generation
        self.recovering_generation = None
        self.finished_generations.append(plan.generation)
        self.pending_plan = None
        self.ready_request_decision_done = False
        self.iteration_durations = []
        self.last_iteration_completed_at = time.monotonic()
        if self.original_rank == 0:
            state.touch_marker(
                f"recovery_ready.{plan.generation}",
                f"world_size={plan.new_world_size}\n",
            )
        state.log(
            f"HSDP recovery resumed rank={self.args.rank} "
            f"world_size={self.args.world_size} iteration={self.args.iteration}"
        )
        return (
            new_model,
            new_optimizer,
            new_scheduler,
            train_iter,
            valid_iter,
            test_iter,
        )

    def signal_finished(self) -> None:
        if self.original_rank == 0:
            for generation in self.finished_generations:
                self.control_plane.signal(f"hsdp_recovery/{generation}/finished")

    def _init_training_process_group(self, plan, new_rank: int) -> None:
        import torch.distributed as dist
        from megatron.core import parallel_state

        store = dist.PrefixStore(
            f"hsdp_recovery/{plan.generation}/training_pg",
            self.control_plane.store,
        )
        dist.init_process_group(
            backend=self.args.distributed_backend,
            store=store,
            world_size=plan.new_world_size,
            rank=new_rank,
            timeout=timedelta(minutes=self.args.distributed_timeout_minutes),
        )
        _call_megatron(
            parallel_state.initialize_model_parallel,
            tensor_model_parallel_size=self.args.tensor_model_parallel_size,
            pipeline_model_parallel_size=self.args.pipeline_model_parallel_size,
            virtual_pipeline_model_parallel_size=(
                self.args.virtual_pipeline_model_parallel_size
            ),
            pipeline_model_parallel_comm_backend=(
                self.args.pipeline_model_parallel_comm_backend
            ),
            use_sharp=self.args.use_sharp,
            context_parallel_size=self.args.context_parallel_size,
            hierarchical_context_parallel_sizes=(
                self.args.hierarchical_context_parallel_sizes
            ),
            hybrid_context_parallel=getattr(
                self.args, "hybrid_context_parallel", False
            ),
            expert_model_parallel_size=self.args.expert_model_parallel_size,
            num_distributed_optimizer_instances=(
                self.args.num_distributed_optimizer_instances
            ),
            expert_tensor_parallel_size=self.args.expert_tensor_parallel_size,
            distributed_timeout_minutes=self.args.distributed_timeout_minutes,
            nccl_communicator_config_path=self.args.nccl_communicator_config_path,
            order=(
                "tp-cp-ep-pp-dp"
                if self.args.use_tp_pp_dp_mapping
                else "tp-cp-ep-dp-pp"
            ),
            create_gloo_process_groups=getattr(
                self.args, "use_gloo_process_groups", True
            ),
            high_priority_stream_groups=getattr(
                self.args, "high_priority_stream_groups", None
            ),
            sharp_enabled_group=getattr(self.args, "sharp_enabled_group", None),
        )

    def _rebuild_microbatch_calculator(self) -> None:
        from megatron.core.num_microbatches_calculator import (
            destroy_num_microbatches_calculator,
            init_num_microbatches_calculator,
        )

        destroy_num_microbatches_calculator()
        _call_megatron(
            init_num_microbatches_calculator,
            rank=self.args.rank,
            global_batch_size=self.args.global_batch_size,
            micro_batch_size=self.args.micro_batch_size,
            data_parallel_size=self.args.data_parallel_size,
            rampup_batch_size=getattr(self.args, "rampup_batch_size", None),
            decrease_batch_size_if_needed=getattr(
                self.args,
                "decrease_batch_size_if_needed",
                False,
            ),
            step_batch_size_schedule=getattr(
                self.args,
                "step_batch_size_schedule",
                None,
            ),
            seq_length=getattr(self.args, "seq_length", None),
        )


def install_hsdp_recovery_runtime() -> None:
    if HSDP_RUNTIME.installed:
        return

    training_modules = _discover_training_modules()
    training = training_modules[0]

    _install_pp_fsdp_mesh_adapter()
    HSDP_RUNTIME.training_module = training
    HSDP_RUNTIME.training_modules = training_modules
    HSDP_RUNTIME.original_setup_model_and_optimizer = training.setup_model_and_optimizer
    HSDP_RUNTIME.original_build_data_iterators = (
        training.build_train_valid_test_data_iterators
    )
    HSDP_RUNTIME.original_train = training.train
    HSDP_RUNTIME.original_train_step = training.train_step
    HSDP_RUNTIME.original_post_training_step_callbacks = (
        training.post_training_step_callbacks
    )

    def setup_model_and_optimizer(model_provider_func, model_type, checkpointing_context=None):
        _validate_hsdp_topology(training.get_args())
        HSDP_RUNTIME.model_provider_func = model_provider_func
        HSDP_RUNTIME.model_type = model_type
        HSDP_RUNTIME.checkpointing_context = checkpointing_context
        return HSDP_RUNTIME.original_setup_model_and_optimizer(
            model_provider_func,
            model_type,
            checkpointing_context=checkpointing_context,
        )

    def build_data_iterators(dataset_provider):
        HSDP_RUNTIME.dataset_provider = dataset_provider
        return HSDP_RUNTIME.original_build_data_iterators(dataset_provider)

    _patch_training_modules("setup_model_and_optimizer", setup_model_and_optimizer)
    _patch_training_modules("build_train_valid_test_data_iterators", build_data_iterators)
    _patch_training_modules("train", _train_with_hsdp_recovery)
    atexit.register(_shutdown_hsdp_distributed_runtime)
    HSDP_RUNTIME.installed = True


def _train_with_hsdp_recovery(
    forward_step_func,
    model,
    optimizer,
    opt_param_scheduler,
    train_data_iterator,
    valid_data_iterator,
    process_non_loss_data_func,
    config,
    checkpointing_context,
    non_loss_data_func,
    inference_model=None,
):
    from megatron.core.utils import get_attr_wrapped_model

    training = HSDP_RUNTIME.training_module
    if training is None:
        training = _discover_training_modules()[0]
        HSDP_RUNTIME.training_module = training
        HSDP_RUNTIME.training_modules = _discover_training_modules()

    args = training.get_args()
    if state.recovery_mode() != "hsdp":
        return _call_megatron(
            HSDP_RUNTIME.original_train,
            forward_step_func,
            model,
            optimizer,
            opt_param_scheduler,
            train_data_iterator,
            valid_data_iterator,
            process_non_loss_data_func,
            config,
            checkpointing_context,
            non_loss_data_func,
            inference_model=inference_model,
        )
    if HSDP_RUNTIME.model_provider_func is None or HSDP_RUNTIME.dataset_provider is None:
        raise RuntimeError("HSDP middleware was installed after Megatron training setup")

    current_model = model
    current_optimizer = optimizer
    current_scheduler = opt_param_scheduler
    current_train_iter = train_data_iterator
    current_valid_iter = valid_data_iterator
    current_flops = args.num_floating_point_operations_so_far
    target_train_iters = int(args.train_iters)

    def apply_pipeline_config(target_model) -> None:
        if args.pipeline_model_parallel_size <= 1:
            return
        config.deallocate_pipeline_outputs = False
        chunks = target_model if isinstance(target_model, list) else [target_model]
        for chunk in chunks:
            get_attr_wrapped_model(
                chunk,
                "config",
                allow_none=False,
            ).deallocate_pipeline_outputs = False

    def rebuild_training_objects():
        strategy = _hsdp_recovery_strategy()
        saved_load = args.load
        saved_pretrained = args.pretrained_checkpoint
        try:
            if strategy != "checkpoint":
                args.load = None
                args.pretrained_checkpoint = None
            return HSDP_RUNTIME.original_setup_model_and_optimizer(
                HSDP_RUNTIME.model_provider_func,
                HSDP_RUNTIME.model_type,
                checkpointing_context=HSDP_RUNTIME.checkpointing_context,
            )
        finally:
            args.load = saved_load
            args.pretrained_checkpoint = saved_pretrained

    def rebuild_data_iterators():
        return HSDP_RUNTIME.original_build_data_iterators(HSDP_RUNTIME.dataset_provider)

    def refresh_training_hooks(rebuilt_model, rebuilt_optimizer) -> None:
        nonlocal config
        config = training.get_model_config(rebuilt_model[0])
        for model_module in rebuilt_model:
            model_module.train()
        config.grad_scale_func = (
            rebuilt_optimizer.scale_loss if rebuilt_optimizer is not None else None
        )
        config.no_sync_func = None
        config.grad_sync_func = None
        config.param_sync_func = None
        if (
            isinstance(rebuilt_model[0], (training.megatron_FSDP, training.DDP))
            and args.overlap_grad_reduce
        ):
            config.no_sync_func = [chunk.no_sync for chunk in rebuilt_model]
            if len(rebuilt_model) == 1:
                config.no_sync_func = config.no_sync_func[0]
            if args.align_grad_reduce:
                config.grad_sync_func = [chunk.start_grad_sync for chunk in rebuilt_model]
                if len(rebuilt_model) == 1:
                    config.grad_sync_func = config.grad_sync_func[0]
        if args.overlap_param_gather and args.align_param_gather:
            config.param_sync_func = [chunk.start_param_sync for chunk in rebuilt_model]
            if len(rebuilt_model) == 1:
                config.param_sync_func = config.param_sync_func[0]
        config.finalize_model_grads_func = training.finalize_model_grads

    apply_pipeline_config(current_model)
    manager = HsdpRecoveryManager(
        args=args,
        rebuild_training_objects=rebuild_training_objects,
        rebuild_data_iterators=rebuild_data_iterators,
        refresh_training_hooks=refresh_training_hooks,
    )
    last_state = state.InMemoryTrainingState.capture(
        iteration=args.iteration,
        consumed_train_samples=args.consumed_train_samples,
        num_floating_point_operations_so_far=current_flops,
        model=current_model,
        optimizer=current_optimizer,
        opt_param_scheduler=current_scheduler,
    )

    def maybe_recover(recovery_state, *, force: bool = False) -> None:
        nonlocal current_model, current_optimizer, current_scheduler
        nonlocal current_train_iter, current_valid_iter, current_flops, last_state

        if not force and not manager.has_triggered_request():
            return
        result = manager.recover(
            recovery_state=recovery_state,
            model=current_model,
            optimizer=current_optimizer,
            opt_param_scheduler=current_scheduler,
            force=force,
        )
        if result is False:
            manager.signal_finished()
            raise _InactiveHsdpTraining
        if result is None:
            return
        (
            current_model,
            current_optimizer,
            current_scheduler,
            current_train_iter,
            current_valid_iter,
            _,
        ) = result
        current_flops = recovery_state.num_floating_point_operations_so_far
        last_state = recovery_state
        apply_pipeline_config(current_model)
        raise _RestartHsdpTraining

    def train_step(
        forward_step_func,
        data_iterator,
        model,
        optimizer,
        opt_param_scheduler,
        config,
        forward_backward_func,
        iteration=0,
    ):
        manager.prepare_pending_request()
        maybe_recover(last_state)
        try:
            output = _call_megatron(
                HSDP_RUNTIME.original_train_step,
                forward_step_func,
                data_iterator,
                model,
                optimizer,
                opt_param_scheduler,
                config,
                forward_backward_func,
                iteration=iteration,
            )
        except BaseException as exc:
            recoverable = state.is_recoverable_comm_error(exc)
            triggered = manager.has_triggered_request()
            force_recover = recoverable and manager.pending_plan is not None
            if not triggered and not force_recover:
                raise
            if not recoverable:
                state.log(
                    f"post-trigger train_step exception at iteration={iteration}: {exc!r}"
                )
            else:
                state.log(
                    f"recoverable collective error at iteration={iteration}: {exc!r}"
                )
            maybe_recover(last_state, force=force_recover)
            raise
        maybe_recover(last_state)
        return output

    def post_training_step_callbacks(
        model,
        optimizer,
        opt_param_scheduler,
        iteration,
        prof,
        num_floating_point_operations_since_last_log_event,
        nsys_nvtx_context=None,
    ):
        nonlocal current_flops, last_state
        output = _call_megatron(
            HSDP_RUNTIME.original_post_training_step_callbacks,
            model,
            optimizer,
            opt_param_scheduler,
            iteration,
            prof,
            num_floating_point_operations_since_last_log_event,
            nsys_nvtx_context=nsys_nvtx_context,
        )
        batch_size = (
            training.mpu.get_data_parallel_world_size()
            * args.micro_batch_size
            * training.get_num_microbatches()
        )
        current_flops += training.num_floating_point_operations(args, batch_size)
        last_state = state.InMemoryTrainingState.capture(
            iteration=iteration,
            consumed_train_samples=args.consumed_train_samples,
            num_floating_point_operations_so_far=current_flops,
            model=model,
            optimizer=optimizer,
            opt_param_scheduler=opt_param_scheduler,
        )
        manager.mark_iteration_complete()
        manager.prepare_pending_request()
        maybe_recover(last_state)
        return output

    def prepare_train_loop_restart() -> None:
        config.no_sync_func = None
        config.grad_sync_func = None
        config.param_sync_func = None
        _reset_interrupted_megatron_timers(training)
        training.print_rank_0(
            "[ftccl-hsdp] restarting Megatron train loop after recovery"
        )

    while True:
        _patch_training_modules("train_step", train_step)
        _patch_training_modules(
            "post_training_step_callbacks",
            post_training_step_callbacks,
        )
        apply_pipeline_config(current_model)
        try:
            result = _call_megatron(
                HSDP_RUNTIME.original_train,
                forward_step_func,
                current_model,
                current_optimizer,
                current_scheduler,
                current_train_iter,
                current_valid_iter,
                process_non_loss_data_func,
                config,
                checkpointing_context,
                non_loss_data_func,
                inference_model=inference_model,
            )
            completed_iteration = _validate_training_completion(
                result,
                target_iteration=target_train_iters,
            )
            # Keep rank 0's TCPStore alive until every survivor has finished
            # its final request poll and left the training loop.
            import torch.distributed as dist

            dist.barrier()
            state.log(
                "Megatron training completed "
                f"iteration={completed_iteration} target={target_train_iters} "
                f"runtime_target={args.train_iters}"
            )
            state.touch_marker(
                f"training_complete.{manager.original_rank}",
                f"iteration={completed_iteration} target={target_train_iters} rank={manager.original_rank}\n",
            )
            manager.signal_finished()
            return result
        except _RestartHsdpTraining:
            prepare_train_loop_restart()
        except _InactiveHsdpTraining:
            return args.iteration, current_flops
        except BaseException as exc:
            recoverable = state.is_recoverable_comm_error(exc)
            triggered = manager.has_triggered_request()
            force_recover = recoverable and manager.pending_plan is not None
            if not triggered and not force_recover:
                raise
            if not recoverable:
                state.log(f"post-trigger train-loop exception: {exc!r}")
            else:
                state.log(f"recoverable train-loop communication error: {exc!r}")
            try:
                maybe_recover(last_state, force=force_recover)
            except _RestartHsdpTraining:
                prepare_train_loop_restart()
                continue
            raise
        finally:
            _patch_training_modules("train_step", HSDP_RUNTIME.original_train_step)
            _patch_training_modules(
                "post_training_step_callbacks",
                HSDP_RUNTIME.original_post_training_step_callbacks,
            )
