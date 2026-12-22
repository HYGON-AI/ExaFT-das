# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
import importlib.util
import json
from dataclasses import replace
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from ftccl_megatron_patch import migration


def plan():
    before = tuple(migration.Placement(r, "node-a", r) for r in range(3))
    after = (*before[:2], migration.Placement(2, "node-b", 0, 1))
    return migration.MigrationPlan(1, 3, before, after, (2,))


def snapshots(root, p):
    for rank in range(p.world_size):
        path = root / f"snapshot.{rank}.pt"
        path.write_bytes(f"state:{rank}:iteration:3".encode())
        migration.write_json(root / f"snapshot.{rank}.json", {
            "rank": rank, "iteration": p.iteration, "world_size": p.world_size,
            "topology": {"world_size": p.world_size}, "consumed_train_samples": 9,
            "sha256": migration.file_digest(path),
        })


def test_plan_round_trip_preserves_logical_ranks():
    p = plan()
    assert migration.MigrationPlan.from_dict(json.loads(json.dumps(p.to_dict()))) == p
    assert p.world_size == 3


@pytest.mark.parametrize("change", [
    {"victims": ()}, {"victims": (2, 2)}, {"victims": (3,)}, {"victims": (0,)},
    {"generation": 2}, {"iteration": 0},
    {"before": (migration.Placement(0, "node-a", 0, 1), *plan().before[1:])},
    {"after": plan().after[:2]},
    {"after": (*plan().after[:2], migration.Placement(2, "node-a", 2, 1))},
    {"after": (*plan().after[:2], migration.Placement(2, "node-b", 0, 0))},
    {"after": (migration.Placement(0, "node-c", 0), *plan().after[1:])},
])
def test_invalid_plan_is_rejected(change):
    with pytest.raises(ValueError):
        replace(plan(), **change).validate()


def test_commit_requires_every_rank(tmp_path):
    p = plan()
    snapshots(tmp_path, p)
    (tmp_path / "snapshot.2.json").unlink()
    with pytest.raises(FileNotFoundError):
        migration.commit_snapshot(tmp_path, p)
    assert not (tmp_path / "committed.json").exists()


@pytest.mark.parametrize("field,value", [("iteration", 2), ("rank", 0),
                                        ("topology", {}), ("consumed_train_samples", 6)])
def test_commit_rejects_inconsistent_snapshots(tmp_path, field, value):
    snapshots(tmp_path, plan())
    path = tmp_path / "snapshot.2.json"
    record = migration.read_json(path)
    record[field] = value
    migration.write_json(path, record)
    with pytest.raises(ValueError):
        migration.commit_snapshot(tmp_path, plan())
    assert not (tmp_path / "committed.json").exists()


def test_corruption_before_commit_is_rejected(tmp_path):
    snapshots(tmp_path, plan())
    (tmp_path / "snapshot.2.pt").write_bytes(b"partial")
    with pytest.raises(ValueError, match="checksum"):
        migration.commit_snapshot(tmp_path, plan())


def test_replacement_validates_commit_and_bytes(tmp_path):
    snapshots(tmp_path, plan())
    migration.commit_snapshot(tmp_path, plan())
    path = migration.validate_snapshot(tmp_path, plan(), 2, {"world_size": 3})
    assert path.name == "snapshot.2.pt"
    with pytest.raises(ValueError, match="topology"):
        migration.validate_snapshot(tmp_path, plan(), 2, {"world_size": 2})
    path.write_bytes(b"corrupt-after-commit")
    with pytest.raises(ValueError, match="checksum"):
        migration.validate_snapshot(tmp_path, plan(), 2, {"world_size": 3})


def test_missing_activation_times_out(tmp_path):
    with pytest.raises(TimeoutError):
        migration.wait_json(tmp_path / "activate.json", 0.01)


def load_launcher():
    path = Path(__file__).resolve().parents[1] / "scripts/run_megatron_migration.py"
    spec = importlib.util.spec_from_file_location("migration_launcher", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("sharded", [False, True])
def test_worker_passes_rank_through_environment(tmp_path, monkeypatch, sharded):
    launcher = load_launcher()
    migration.write_json(tmp_path / "plan.json", plan().to_dict())
    migration.write_json(tmp_path / "launch.json", {
        "repo": str(tmp_path), "python": "python3",
        "training_args": ["--use-megatron-fsdp"] if sharded else ["--help"],
        "master_addr": "127.0.0.1", "master_port": 30620, "timeout": 1,
    })
    captured = {}

    class Child:
        pid = 123

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    def popen(command, **kwargs):
        captured.update(command=command, **kwargs)
        return Child()

    monkeypatch.setattr(launcher.subprocess, "Popen", popen)
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    assert launcher.worker(tmp_path, 2, 0) == 0
    assert captured["command"] == ["python3", str(tmp_path / "Megatron-LM/pretrain_gpt.py"),
                                   "--use-megatron-fsdp" if sharded else "--help"]
    assert captured["env"]["CUDA_DEVICE_MAX_CONNECTIONS"] == ("8" if sharded else "1")
    assert captured["env"]["RANK"] == "2"
    assert captured["env"]["WORLD_SIZE"] == "3"
    assert captured["env"]["LOCAL_RANK"] == "0"
    assert captured["env"]["MEGATRON_SKIP_UNIFIED_MEMORY_BUILD"] == "1"
    assert captured["env"]["TORCHDYNAMO_DISABLE"] == "1"


def test_acceptance_rejects_survivor_restart_and_missing_progress():
    launcher = load_launcher()
    initial = [{"host": "a", "pid": 10 + r} for r in range(3)]
    final = [*initial[:2], {"host": "b", "pid": 90}]
    restored = [{"rank": r, "pid": final[r]["pid"], "generation": 1, "iteration": 3} for r in range(3)]
    progress = [{**record, "iteration": 4} for record in restored]
    complete = [{**record, "iteration": 6} for record in restored]
    launcher.validate_result(plan(), initial, final, restored, progress, complete)
    with pytest.raises(ValueError, match="survivor"):
        launcher.validate_result(plan(), initial, [{"host": "a", "pid": 99}, *final[1:]], restored, progress, complete)
    with pytest.raises(ValueError, match="advance"):
        launcher.validate_result(plan(), initial, final, restored, restored, complete)
