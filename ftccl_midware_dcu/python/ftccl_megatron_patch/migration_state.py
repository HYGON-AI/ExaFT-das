# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Portable local shards for fixed-rank DP/HSDP migration.

Only CPU values and shard coordinates cross the process boundary. DTensors are
rebound to the freshly constructed model's mesh; this is not a resharding path.
"""
from . import state


def prepare_model(model):
    # Float16Module.state_dict bypasses its own pre-hooks. Explicitly expose
    # optimizer/main-weight DTensors instead of rounded BF16 training weights.
    for chunk in model:
        chunk.module._replace_param_with_distributed_if_needed()


def check_shard(saved, target, metadata=None):
    if not callable(getattr(target, "to_local", None)):
        raise ValueError("migration shard target is not a DTensor")
    if metadata is None:
        metadata = state._single_dtensor_chunk_metadata(target)
    if (metadata is None or saved.offsets is None or saved.sizes is None
            or metadata != (saved.offsets, saved.sizes)
            or tuple(target.shape) != saved.shape
            or tuple(target.stride()) != saved.stride
            or tuple(target.to_local().shape) != tuple(saved.local_tensor.shape)):
        raise ValueError("migration shard ownership or layout changed")


def check_model_shards(snapshot, model):
    chunks = state._unwrap_model_chunks(model)
    if len(chunks) != len(snapshot.model_state_dicts):
        raise ValueError("migration model chunk count changed")
    for chunk, saved in zip(chunks, snapshot.model_state_dicts):
        target = chunk.state_dict()
        if saved.keys() != target.keys():
            raise ValueError("migration model state keys changed")
        for key, value in saved.items():
            if isinstance(value, state.SavedDTensorShard) != callable(getattr(target[key], "to_local", None)):
                raise ValueError("migration model shard representation changed; recreate the snapshot")
            if isinstance(value, state.SavedDTensorShard):
                check_shard(value, target[key])


def _optimizers(optimizer):
    return getattr(optimizer, "chained_optimizers", [optimizer])


def _optimizer_targets(saved, optimizer):
    groups = optimizer.param_groups
    if len(groups) != len(saved["param_groups"]):
        raise ValueError("migration optimizer parameter group count changed")
    targets = {}
    for before, after in zip(saved["param_groups"], groups):
        if len(before["params"]) != len(after["params"]):
            raise ValueError("migration optimizer parameter count changed")
        for param_id, target in zip(before["params"], after["params"]):
            # Empty shards have no Adam state. Every rank must nevertheless
            # perform metadata collectives for the same complete parameter list.
            metadata = state._single_dtensor_chunk_metadata(target)
            if metadata is None:
                raise ValueError("migration optimizer requires local shard metadata")
            targets[param_id] = (target, metadata)
    return targets


def capture_optimizer(optimizer):
    entries = []
    for child in _optimizers(optimizer):
        if not child.ddp_config.use_megatron_fsdp:
            raise ValueError("migration requires all HSDP optimizer chunks to use Megatron-FSDP")
        saved = child.optimizer.state_dict()
        targets = _optimizer_targets(saved, child.optimizer)
        values = {}
        for param_id, param_state in saved["state"].items():
            target, metadata = targets[param_id]
            values[param_id] = {}
            for name, value in param_state.items():
                if callable(getattr(value, "to_local", None)):
                    if value.placements != target.placements or value.device_mesh != target.device_mesh:
                        raise ValueError("migration optimizer moment layout differs from parameter")
                    value = state.SavedDTensorShard(
                        value.to_local().detach().cpu().clone(), *metadata,
                        tuple(value.shape), tuple(value.stride()),
                    )
                    check_shard(value, target, metadata)
                else:
                    value = state._clone_to_cpu(value)
                values[param_id][name] = value
        scaler = getattr(child, "grad_scaler", None)
        entries.append({
            "optimizer": {**state._clone_to_cpu({k: v for k, v in saved.items() if k != "state"}),
                          "state": values},
            "grad_scaler": state._clone_to_cpu(scaler.state_dict()) if scaler is not None else None,
        })
    return entries


def restore_optimizer(optimizer, entries):
    from torch.distributed.tensor import DTensor

    children = _optimizers(optimizer)
    if len(children) != len(entries):
        raise ValueError("migration optimizer chunk count changed")
    for child, entry in zip(children, entries):
        saved = entry["optimizer"]
        targets = _optimizer_targets(saved, child.optimizer)
        restored = {}
        for param_id, values in saved["state"].items():
            target, metadata = targets[param_id]
            restored[param_id] = {}
            for name, value in values.items():
                if isinstance(value, state.SavedDTensorShard):
                    check_shard(value, target, metadata)
                    value = DTensor.from_local(
                        value.local_tensor.to(target.to_local().device),
                        target.device_mesh, target.placements, run_check=False,
                        shape=target.shape, stride=target.stride(),
                    )
                # Adam's scalar step is not a parameter shard.
                restored[param_id][name] = value
        child.optimizer.load_state_dict({**saved, "state": restored})
        scaler = getattr(child, "grad_scaler", None)
        if (scaler is None) != (entry["grad_scaler"] is None):
            raise ValueError("migration optimizer loss scaler changed")
        if scaler is not None:
            scaler.load_state_dict(entry["grad_scaler"])


def install_model_weights(model):
    # Megatron's state_dict pre-hook exposes the FP32 optimizer/main weights.
    # Direct snapshot copies do not invoke its load_state_dict post-hook.
    for chunk in model:
        chunk.param_and_grad_buffer.copy_main_weights_to_model_weights()


def clear_dtensor_cache():
    from torch.distributed.tensor import DTensor

    # PyTorch 2.9 compares meshes by rank layout, not process-group incarnation.
    # Cached output specs can otherwise put the old mesh into new DTensors.
    DTensor._op_dispatcher.sharding_propagator.propagate_op_sharding.cache.cache_clear()
