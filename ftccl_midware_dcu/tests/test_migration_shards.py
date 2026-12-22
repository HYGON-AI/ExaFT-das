# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python'))
from ftccl_megatron_patch.migration_runtime import topology, validate_args


def test_bf16_capture_preserves_fp32_main_weights(monkeypatch):
    torch = pytest.importorskip('torch')
    from megatron.core.transformer.module import Float16Module
    from megatron.core.tensor_parallel import random as megatron_random
    from ftccl_megatron_patch import migration_runtime, migration_state, state

    class ShardedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            linear = torch.nn.Linear(2, 1, bias=False)
            main_weight = torch.nn.Parameter(torch.tensor([[1.003, 2.007]]))
            linear.weight.data.copy_(main_weight)
            self.buffer = SimpleNamespace(main_weight=main_weight)
            self.module = Float16Module(SimpleNamespace(fp16=False, bf16=True), linear)
            self.module.register_state_dict_pre_hook(
                lambda *args: self._replace_param_with_distributed_if_needed())

        def _replace_param_with_distributed_if_needed(self):
            self.module.module.weight = self.buffer.main_weight

    sharded = ShardedModel()
    # The real Float16Module override delegates state_dict without running its hook.
    assert sharded.state_dict()['module.weight'].dtype == torch.bfloat16
    model = [SimpleNamespace(module=sharded)]
    monkeypatch.setattr(state, '_unwrap_model_chunks', lambda model: [model[0].module])
    monkeypatch.setattr(migration_state, 'capture_optimizer', lambda optimizer: None)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(megatron_random, 'get_cuda_rng_tracker',
                        lambda: SimpleNamespace(get_states=lambda: {}))
    args = SimpleNamespace(use_megatron_fsdp=True, iteration=3, consumed_train_samples=12,
                           num_floating_point_operations_so_far=0)
    snapshot = migration_runtime.capture(args, model, None, None)['state']
    saved = snapshot.model_state_dicts[0]['module.weight']
    assert saved.dtype == torch.float32
    assert torch.equal(saved, sharded.buffer.main_weight)


def test_dp_and_hsdp_share_migration_validation():
    validate_args(SimpleNamespace())
    hsdp = SimpleNamespace(use_megatron_fsdp=True, use_distributed_optimizer=True,
                           num_distributed_optimizer_instances=2)
    validate_args(hsdp)
    assert topology(hsdp)['num_distributed_optimizer_instances'] == 2
    with pytest.raises(ValueError, match='Megatron-FSDP'):
        validate_args(SimpleNamespace(use_distributed_optimizer=True))
    with pytest.raises(ValueError, match='model-parallel'):
        validate_args(SimpleNamespace(pipeline_model_parallel_size=2))


def test_model_restore_rejects_unsharded_low_precision_snapshot(monkeypatch):
    torch = pytest.importorskip('torch')
    from ftccl_megatron_patch import migration_state, state

    saved = SimpleNamespace(model_state_dicts=[{'weight': torch.ones(2, dtype=torch.bfloat16)}])
    target = SimpleNamespace(to_local=lambda: torch.ones(2))
    chunk = SimpleNamespace(state_dict=lambda: {'weight': target})
    monkeypatch.setattr(state, '_unwrap_model_chunks', lambda model: [chunk])
    with pytest.raises(ValueError, match='representation changed'):
        migration_state.check_model_shards(saved, [chunk])


def test_local_optimizer_shards_survive_new_mesh(tmp_path):
    pytest.importorskip('torch')
    pytest.importorskip('megatron.core')
    children, logs = [], []
    env = os.environ.copy()
    env.update(FTCCL_PATCH_ENABLE='0', OMP_NUM_THREADS='1',
               MEGATRON_SKIP_UNIFIED_MEMORY_BUILD='1', GLOO_SOCKET_IFNAME='lo')
    try:
        for rank in range(4):
            log = (tmp_path / f'rank{rank}.log').open('wb')
            logs.append(log)
            children.append(subprocess.Popen(
                [sys.executable, str(Path(__file__).with_name('migration_shard_worker.py')),
                 str(rank), str(tmp_path)], env=env, stdout=log, stderr=subprocess.STDOUT))
        for child in children:
            assert child.wait(timeout=60) == 0, '\n'.join(p.read_text() for p in tmp_path.glob('*.log'))
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=10)
        for log in logs:
            log.close()
