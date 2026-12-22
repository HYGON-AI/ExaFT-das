# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Recreate a real 2x2 Gloo mesh and restore uneven/empty optimizer shards."""
from dataclasses import replace
import io
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python'))
from ftccl_megatron_patch import migration_state, state

rank = int(sys.argv[1])
root = Path(sys.argv[2])


def setup(generation):
    dist.init_process_group('gloo', init_method=f'file://{root}/store{generation}',
                            rank=rank, world_size=4)
    mesh = init_device_mesh('cpu', (2, 2), mesh_dim_names=('replica', 'shard'))

    def parameter(rows):
        shard = rank % 2
        size = (rows + 1) // 2 if shard == 0 else rows // 2
        values = torch.arange(size * 3, dtype=torch.float32).reshape(size, 3) + rank + 1
        return torch.nn.Parameter(DTensor.from_local(values, mesh, (Replicate(), Shard(0)),
                                  run_check=False, shape=torch.Size((rows, 3)), stride=(3, 1)))

    params = [parameter(5), parameter(1)]
    optimizer = torch.optim.AdamW(params, lr=0.01)
    wrapper = SimpleNamespace(optimizer=optimizer, ddp_config=SimpleNamespace(use_megatron_fsdp=True),
                              grad_scaler=None)
    return mesh, params, wrapper


mesh, params, optimizer = setup(0)
for param in params:
    param.grad = torch.ones_like(param) if param.to_local().numel() else None
optimizer.optimizer.step()
saved_weights = [state._clone_model_value_to_cpu(param) for param in params]
saved_optimizer = migration_state.capture_optimizer(optimizer)
assert all(isinstance(item, state.SavedDTensorShard) for item in saved_weights)
assert saved_weights[1].local_tensor.numel() == (3 if rank % 2 == 0 else 0)
stream = io.BytesIO()
torch.save((saved_weights, saved_optimizer), stream)
# No process group or DeviceMesh is serialized, even when optimizer moments are DTensors.
assert b'DeviceMesh' not in stream.getvalue()
optimizer.optimizer.step()
expected_weights = [param.to_local().detach().clone() for param in params]
expected_optimizer = migration_state.capture_optimizer(optimizer)
dist.barrier()
dist.destroy_process_group()
migration_state.clear_dtensor_cache()

new_mesh, targets, restored_optimizer = setup(1)
assert new_mesh is not mesh
stream.seek(0)
saved_weights, saved_optimizer = torch.load(stream, weights_only=False)
for saved, target in zip(saved_weights, targets):
    migration_state.check_shard(saved, target)
    with torch.no_grad():
        target.to_local().copy_(saved.local_tensor)
    try:
        migration_state.check_shard(replace(saved, offsets=tuple(x + 1 for x in saved.offsets)), target)
    except ValueError as error:
        assert 'ownership' in str(error)
    else:
        raise AssertionError('same-size wrong-owner shard was accepted')
    target.grad = torch.ones_like(target) if target.to_local().numel() else None
migration_state.restore_optimizer(restored_optimizer, saved_optimizer)
for values in restored_optimizer.optimizer.state.values():
    assert not isinstance(values['step'], DTensor)
    assert values['exp_avg'].device_mesh is new_mesh
restored_optimizer.optimizer.step()
actual_optimizer = migration_state.capture_optimizer(restored_optimizer)
for expected, actual in zip(expected_weights, targets):
    assert torch.equal(expected, actual.to_local())
for key, expected in expected_optimizer[0]['optimizer']['state'].items():
    actual = actual_optimizer[0]['optimizer']['state'][key]
    for name, value in expected.items():
        other = actual[name]
        if isinstance(value, state.SavedDTensorShard):
            assert (value.shape, value.offsets, value.sizes) == (other.shape, other.offsets, other.sizes)
            assert torch.equal(value.local_tensor, other.local_tensor)
        else:
            assert torch.equal(value, other)
dist.barrier()
dist.destroy_process_group()
print(f'MIGRATION_SHARD_PASS rank={rank}', flush=True)
