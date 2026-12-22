# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from ftccl_megatron_patch import migration
from ftccl_megatron_patch.car_worker import publish_snapshot


def test_worker_publishes_full_state_before_commit_record(tmp_path):
    before = (migration.Placement(0, "a", 0), migration.Placement(1, "a", 1))
    plan = migration.MigrationPlan(1, 2, before, (before[0], migration.Placement(1, "b", 0, 1)), (1,))
    snapshot = SimpleNamespace(iteration=3, consumed_train_samples=12,
        model_state_dicts=[{"weight": [1, 2]}], optimizer_state_dict={"state": {}},
        opt_param_scheduler_state_dict={}, cpu_rng_state=b"rng")
    payload = dict(state=snapshot, python_rng=(), numpy_rng=(), tracker_rng={}, digest="state-digest")
    topology = dict(train_iters=10, global_batch_size=4)
    publish_snapshot(tmp_path, plan, 0, payload, topology, 2.0, pickle.dump)
    directory = tmp_path / "iteration.3"
    record = migration.read_json(directory / "snapshot.0.json")
    assert record["consumed_train_samples"] == 12 and record["target_samples"] == 40
    assert record["training_seconds"] == 2 and record["state_complete"]
    assert record["sha256"] == migration.file_digest(directory / "snapshot.0.pt")
    with (directory / "snapshot.0.pt").open("rb") as source:
        assert pickle.load(source)["state"].model_state_dicts == [{"weight": [1, 2]}]
    assert not (directory / "committed.json").exists()


def test_worker_rejects_partial_optimizer_state_before_publication(tmp_path):
    plan = SimpleNamespace(world_size=2)
    payload = dict(state=SimpleNamespace(iteration=2, model_state_dicts=[{}],
                   optimizer_state_dict=None, cpu_rng_state=b"rng"),
                   python_rng=(), numpy_rng=(), tracker_rng={})
    with pytest.raises(ValueError, match="complete"):
        publish_snapshot(tmp_path, plan, 0, payload, {}, 1, pickle.dump)
    assert not list(tmp_path.iterdir())
