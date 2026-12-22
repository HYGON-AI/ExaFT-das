# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from ftccl_megatron_patch import migration
from ftccl_megatron_patch.car_session import supervise, checkpoint_exit_code, wait_for_commit, apply_decision
from ftccl_megatron_patch.car_profile import CostModel
from test_car_control import fixture
from test_recovery_strategy import registry_with_repair


@pytest.mark.parametrize("strategy", ["checkpoint", "bypass", "migration", "local-repair"])
@pytest.mark.parametrize("stagger", [None, "complete", "exit"])
def test_confirmed_failure_dispatches_actual_process_protocol(tmp_path, monkeypatch, strategy, stagger):
    plan, model = fixture(tmp_path)
    data = model.to_dict()
    for record in data["configurations"].values():
        for name, phase in (("checkpoint", "restart_seconds"), ("bypass", "reconfigure_seconds"),
                            ("migration", "allocate_seconds")):
            record[name][phase] = 0 if name == strategy else 100
    handles = {}
    launched = []
    statuses = {}
    terminal_stage = threading.Event()
    terminal_polled = threading.Event()
    if stagger:
        from ftccl_megatron_patch import car_session
        original_wait = car_session._wait

        def staged_wait(root, names, *args, **kwargs):
            if names[0].startswith(stagger + ".") and not (stagger == "exit" and names[0].endswith(".0.json") and strategy == "checkpoint"):
                terminal_stage.set()
            return original_wait(root, names, *args, **kwargs)

        monkeypatch.setattr(car_session, "_wait", staged_wait)

    def launch(placement):
        identity = placement.rank, placement.incarnation
        launched.append(identity)
        def poll():
            status = statuses.get(identity)
            if status == 0:
                terminal_polled.set()
            return status

        handles[identity] = SimpleNamespace(poll=poll)
        migration.write_json(tmp_path / f"worker.{placement.rank}.{placement.incarnation}.json",
                             {"rank": placement.rank, "incarnation": placement.incarnation,
                              "pid": 100 + 10 * placement.incarnation + placement.rank, "host": placement.host})

    for placement in plan.before:
        launch(placement)
    migration.write_json(tmp_path / "exit.3.0.json", {"status": -9})
    errors = []

    def workers():
        try:
            migration.wait_json(tmp_path / "fault.json", 3)
            for rank in (0, 1, 2):
                migration.write_json(tmp_path / f"interrupted.{rank}.json", {"rank": rank, "generation": 1})
            decision = migration.wait_json(tmp_path / "car.decision.json", 3)
            assert decision["strategy"] == strategy
            if strategy == "checkpoint":
                for rank in (0, 1, 2):
                    migration.write_json(tmp_path / f"exit.{rank}.0.json", {"status": checkpoint_exit_code})
            terminal = []
            for rank in decision["active_ranks"]:
                incarnation = 1 if strategy == "checkpoint" or rank == 3 else 0
                identity = migration.wait_json(tmp_path / f"worker.{rank}.{incarnation}.json", 3)
                record = dict(rank=rank, pid=identity["pid"], generation=1,
                              iteration=decision["source_iteration"], digest="test", load_seconds=1,
                              init_seconds=1, join_seconds=1, adapt_seconds=1, reconfigure_seconds=1)
                migration.write_json(tmp_path / f"restored.{rank}.json", record)
                terminal.append((rank, incarnation, record))
            if stagger == "complete":
                assert terminal_stage.wait(3)
            for index, (rank, incarnation, record) in enumerate(terminal):
                migration.write_json(tmp_path / f"progress.{rank}.json", dict(record,
                                     iteration=record["iteration"] + 1, consumed_train_samples=40,
                                     training_seconds=1, topology=decision["topology"]))
                migration.write_json(tmp_path / f"complete.{rank}.json", dict(record, iteration=10))
                if stagger != "exit":
                    migration.write_json(tmp_path / f"exit.{rank}.{incarnation}.json", {"status": 0})
                    if stagger and index == 0:
                        statuses[(rank, incarnation)] = 0
                        assert terminal_polled.wait(3)
            if stagger == "exit":
                assert terminal_stage.wait(3)
                for index, (rank, incarnation, record) in enumerate(terminal):
                    migration.write_json(tmp_path / f"exit.{rank}.{incarnation}.json", {"status": 0})
                    if index == 0:
                        statuses[(rank, incarnation)] = 0
                        assert terminal_polled.wait(3)
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=workers)
    thread.start()
    try:
        registry = registry_with_repair() if strategy == "local-repair" else None
        result = supervise(tmp_path, plan, handles, launch, lambda: None, CostModel(data, registry=registry), 5)
    finally:
        terminal_stage.set()
        terminal_polled.set()
        thread.join(timeout=5)
    assert not errors
    assert not thread.is_alive()
    assert result["strategy"] == strategy and result["status"] == "PASS"
    replacements = launched[4:]
    expected = [(r, 1) for r in range(4)] if strategy == "checkpoint" else ([(3, 1)] if strategy in ("migration", "local-repair") else [])
    assert replacements == expected
    assert migration.read_json(tmp_path / "car.decision.json")["generation"] == 1
    assert (tmp_path / "car.profile.json").exists()


def test_clean_exit_without_completion_is_still_rejected(tmp_path):
    from ftccl_megatron_patch.car_session import _wait
    handles = {(0, 0): SimpleNamespace(poll=lambda: 0)}
    migration.write_json(tmp_path / "exit.0.0.json", {"status": 0})
    with pytest.raises(RuntimeError, match="exited before"):
        _wait(tmp_path, ["complete.0.json"], handles, set(), 0.1)


def test_commit_wait_is_interrupted_by_confirmed_failure(tmp_path):
    plan, _ = fixture(tmp_path)
    migration.write_json(tmp_path / "fault.json", {"generation": 1, "iteration": 2, "failed_ranks": [3]})
    assert wait_for_commit(tmp_path, 4, 0.1) is False


def test_commit_wait_returns_only_for_that_iteration(tmp_path):
    plan, _ = fixture(tmp_path)
    assert wait_for_commit(tmp_path, 3, 0.1) is True
    with pytest.raises(TimeoutError):
        wait_for_commit(tmp_path, 4, 0.01)


def test_unexpected_failure_never_executes_an_unrelated_plan(tmp_path):
    plan, model = fixture(tmp_path)
    migration.write_json(tmp_path / "exit.2.0.json", {"status": -9})
    handles = {(r, 0): SimpleNamespace(poll=lambda: None) for r in range(4)}
    launched = []
    with pytest.raises(RuntimeError, match="unexpected"):
        supervise(tmp_path, plan, handles, launched.append, lambda: None, model, 0.1)
    assert not launched and not (tmp_path / "car.decision.json").exists()


def test_bypass_rebinds_process_rank_without_changing_training_target(tmp_path):
    from ftccl_megatron_patch.car_control import recovery_decision
    plan, model = fixture(tmp_path)
    decision = recovery_decision(tmp_path, plan, model)
    argv = ["pretrain.py", "--global-batch-size", "4", "--train-iters", "10",
            "--num-distributed-optimizer-instances=2"]
    env = {"RANK": "1", "WORLD_SIZE": "4"}
    apply_decision(decision, plan, 1, argv, env)
    assert env == {"RANK": "1", "WORLD_SIZE": "2"}
    assert argv == ["pretrain.py", "--global-batch-size", "4", "--train-iters", "10",
                    "--num-distributed-optimizer-instances", "1"]
    with pytest.raises(ValueError):
        apply_decision(decision, plan, 2, argv, env)
