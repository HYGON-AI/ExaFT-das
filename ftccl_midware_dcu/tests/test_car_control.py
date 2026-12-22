# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from ftccl_megatron_patch import migration
from ftccl_megatron_patch.car_control import (
    commit_iteration, recovery_decision, worker_action, validate_decision,
)
from ftccl_megatron_patch.car_profile import CostModel, configuration_id


def fixture(root):
    before = tuple(migration.Placement(r, "node-a", r) for r in range(4))
    plan = migration.MigrationPlan(1, 2, before, (*before[:3], migration.Placement(3, "node-b", 0, 1)), (3,))
    topology = dict(world_size=4, tensor_model_parallel_size=1, pipeline_model_parallel_size=1,
                    context_parallel_size=1, expert_model_parallel_size=1,
                    micro_batch_size=1, global_batch_size=4, train_iters=10,
                    num_distributed_optimizer_instances=2, use_megatron_fsdp=True,
                    use_tp_pp_dp_mapping=False)
    fingerprint = {"device": "test-device", "torch": "test-torch", "hip": "test-hip"}
    for rank in range(4):
        migration.write_json(root / f"ready.{rank}.json", {"fingerprint": fingerprint})
    migration.write_json(root / "resource.3.json", {"fingerprint": fingerprint, "joinable": True})
    for iteration in (2, 3):
        directory = root / f"iteration.{iteration}"
        directory.mkdir()
        for rank in range(4):
            path = directory / f"snapshot.{rank}.pt"
            path.write_bytes(b"state")
            migration.write_json(directory / f"snapshot.{rank}.json", dict(
                rank=rank, iteration=iteration, world_size=4, topology=topology,
                consumed_train_samples=iteration * 4, state_complete=True,
                target_samples=40, sha256=migration.file_digest(path), digest="test"))
        commit_iteration(root, plan, iteration)
    shrunk = dict(topology, world_size=2, num_distributed_optimizer_instances=1)
    profiles = {}
    for config in (topology, shrunk):
        profiles[configuration_id(config)] = dict(
            topology=config, throughput=4,
            checkpoint=dict(restart_seconds=20, init_seconds=2, bandwidth_bytes_per_second=5),
            bypass=dict(reconfigure_seconds=1, adapt_seconds=1),
            migration=dict(allocate_seconds=5, join_seconds=2, adapt_seconds=2,
                           bandwidth_bytes_per_second=5))
    return plan, CostModel(dict(schema="ftccl.car.profile.v1", configurations=profiles))


def test_decision_uses_latest_commit_and_expands_hsdp_replica(tmp_path):
    plan, model = fixture(tmp_path)
    result = recovery_decision(tmp_path, plan, model)
    assert result["strategy"] == "bypass"
    assert result["active_ranks"] == [0, 1]
    assert result["failed_ranks"] == [3]
    assert result["source_iteration"] == 3
    assert result["completed_samples"] == 12
    assert result["remaining_samples"] == 28
    assert result["rollback_samples"] == 0
    assert result["costs_seconds"]["checkpoint"] == 34  # 20+20/5+2+(28+4)/4
    assert result["costs_seconds"]["bypass"] == 9
    assert result["costs_seconds"]["migration"] == 17  # 5+5/5+2+2+28/4


def test_partial_iteration_never_advances_commit(tmp_path):
    plan, model = fixture(tmp_path)
    directory = tmp_path / "iteration.4"
    directory.mkdir()
    assert not commit_iteration(tmp_path, plan, 4)
    assert recovery_decision(tmp_path, plan, model)["source_iteration"] == 3


def test_migration_can_be_selected_with_compatible_spare(tmp_path):
    plan, model = fixture(tmp_path)
    data = model.to_dict()
    for record in data["configurations"].values():
        record["bypass"]["reconfigure_seconds"] = 100
    result = recovery_decision(tmp_path, plan, CostModel(data))
    assert result["strategy"] == "migration"
    assert result["active_ranks"] == [0, 1, 2, 3]
    assert result["source_iteration"] == 3
    assert result["rollback_samples"] == 0


def test_checkpoint_rolls_back_and_restarts_all_ranks(tmp_path):
    plan, model = fixture(tmp_path)
    data = model.to_dict()
    for record in data["configurations"].values():
        record["bypass"]["reconfigure_seconds"] = 100
        record["migration"]["allocate_seconds"] = 100
    result = recovery_decision(tmp_path, plan, CostModel(data))
    assert result["strategy"] == "checkpoint"
    assert result["source_iteration"] == 2
    assert result["rollback_samples"] == 4
    assert worker_action(result, 0, 0) == "restart"
    assert worker_action(result, 0, 1) == "restore"


def test_unavailable_or_mismatched_spare_excludes_restart_and_migration(tmp_path):
    plan, model = fixture(tmp_path)
    migration.write_json(tmp_path / "resource.3.json", {"fingerprint": {}, "joinable": True})
    result = recovery_decision(tmp_path, plan, CostModel(dict(
        schema="ftccl.car.profile.v1", configurations={})))
    assert result["strategy"] == "bypass"
    assert set(result["rejected"]) == {"checkpoint", "migration"}
    assert result["costs_seconds"] == {}


def test_corrupted_latest_state_rejects_in_place_candidates(tmp_path):
    plan, model = fixture(tmp_path)
    (tmp_path / "iteration.3/snapshot.0.pt").write_bytes(b"broken")
    result = recovery_decision(tmp_path, plan, model)
    assert result["strategy"] == "checkpoint"
    assert set(result["rejected"]) == {"bypass", "migration"}


@pytest.mark.parametrize("metadata", [None, "{broken", "{}", '{"ranks": []}',
    '{"ranks": [{}]}'])
@pytest.mark.parametrize("strategy", ["bypass", "migration"])
def test_invalid_checkpoint_metadata_does_not_abort_other_candidates(tmp_path, metadata, strategy):
    plan, model = fixture(tmp_path)
    path = tmp_path / "iteration.2/committed.json"
    if metadata is None:
        path.unlink()
    else:
        path.write_text(metadata)
    data = model.to_dict()
    if strategy == "migration":
        for record in data["configurations"].values():
            record["bypass"]["reconfigure_seconds"] = 100
    result = recovery_decision(tmp_path, plan, CostModel(data))
    assert result["strategy"] == strategy
    assert "checkpoint" in result["rejected"]
    assert result["context"]["checkpoint"]["saved_work"] is None
    assert result["rollback_samples"] == 0


def test_incomplete_training_state_cannot_be_committed(tmp_path):
    plan, model = fixture(tmp_path)
    record = migration.read_json(tmp_path / "iteration.3/snapshot.1.json")
    record["state_complete"] = False
    migration.write_json(tmp_path / "iteration.3/snapshot.1.json", record)
    with pytest.raises(ValueError, match="complete"):
        commit_iteration(tmp_path, plan, 3)


def test_nonintegral_survivor_batch_excludes_bypass(tmp_path):
    plan, model = fixture(tmp_path)
    # Four unsharded DP ranks -> three survivors; GBS=4 cannot divide into 3 ranks.
    for iteration in (2, 3):
        for rank in range(4):
            path = tmp_path / f"iteration.{iteration}/snapshot.{rank}.json"
            record = migration.read_json(path)
            record["topology"].update(num_distributed_optimizer_instances=1, use_megatron_fsdp=False)
            migration.write_json(path, record)
        commit_iteration(tmp_path, plan, iteration)
    with pytest.raises(ValueError, match="missing cost"):
        recovery_decision(tmp_path, plan, model)  # Two feasible strategies still need matching measurements.


def test_decision_identity_and_strategy_are_checked_before_execution(tmp_path):
    plan, model = fixture(tmp_path)
    result = recovery_decision(tmp_path, plan, model)
    validate_decision(result, plan)
    for change in ({"generation": 2}, {"failed_ranks": [2]}, {"strategy": "typo"},
                   {"active_ranks": [1]}, {"source_iteration": 1}):
        with pytest.raises(ValueError):
            validate_decision(dict(result, **change), plan)
    assert worker_action(result, 0, 0) == "resume"
    assert worker_action(result, 2, 0) == "retire"
