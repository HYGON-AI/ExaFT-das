# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Exercise the installed pretrain wrapper without a model, accelerator or job."""
import dataclasses
import os
import pickle
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from ftccl_megatron_patch import migration, migration_runtime
from ftccl_megatron_patch.car_control import commit_iteration
from ftccl_megatron_patch.car_worker import publish_snapshot


@dataclasses.dataclass
class Snapshot:
    iteration: int
    consumed_train_samples: int
    model_state_dicts: list = dataclasses.field(default_factory=lambda: [{"weight": 1}])
    optimizer_state_dict: dict = dataclasses.field(default_factory=lambda: {"state": {}})
    opt_param_scheduler_state_dict: dict = dataclasses.field(default_factory=dict)
    cpu_rng_state: bytes = b"rng"

    def restore(self, *, args, model, optimizer, opt_param_scheduler):
        args.iteration = self.iteration
        args.consumed_train_samples = self.consumed_train_samples


def payload(iteration, samples):
    return dict(state=Snapshot(iteration, samples), python_rng=(), numpy_rng=(), tracker_rng={},
                consumed_valid_samples=0, digest=f"{iteration}:{samples}")


@pytest.mark.parametrize("strategy,trigger", [("checkpoint", "step"), ("bypass", "step"),
    ("migration", "step"), ("migration", "commit"), ("migration", "timing"), ("local-repair", "step")])
def test_installed_pretrain_wrapper_executes_canonical_decision(tmp_path, monkeypatch, strategy, trigger):
    # Use the real rank-layout algorithm; replace only device/framework execution.
    from megatron.core.parallel_state import RankGenerator
    import megatron.core
    if strategy == "local-repair":
        from ftccl_megatron_patch import recovery_strategy
        from test_recovery_strategy import registry_with_repair
        monkeypatch.setattr(recovery_strategy, "_registry", registry_with_repair())
        monkeypatch.setattr(recovery_strategy, "_initialized", True)

    before = (migration.Placement(0, "a", 0), migration.Placement(1, "a", 1))
    plan = migration.MigrationPlan(1, 2, before, (before[0], migration.Placement(1, "b", 0, 1)), (1,))
    args = SimpleNamespace(world_size=2, rank=0, iteration=0, consumed_train_samples=0,
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1, context_parallel_size=1,
        expert_model_parallel_size=1, micro_batch_size=1, global_batch_size=2,
        train_iters=10, num_distributed_optimizer_instances=1, use_megatron_fsdp=False,
        num_floating_point_operations_so_far=0, load=None)
    topology = migration_runtime.topology(args)
    for iteration in (2, 3):
        for rank in (0, 1):
            publish_snapshot(tmp_path, plan, rank, payload(iteration, iteration * 2), topology, 1, pickle.dump)
        commit_iteration(tmp_path, plan, iteration)
    decision = dict(generation=1, failed_ranks=[1], strategy=strategy,
        active_ranks=[0] if strategy == "bypass" else [0, 1],
        source_iteration=2 if strategy == "checkpoint" else 3,
        completed_samples=6, remaining_samples=14,
        rollback_samples=2 if strategy == "checkpoint" else 0,
        restart_ranks=[0, 1] if strategy == "checkpoint" else [],
        launch_ranks=[0, 1] if strategy == "checkpoint" else ([] if strategy == "bypass" else [1]),
        argv_overrides={"--num-distributed-optimizer-instances": "1"} if strategy == "bypass" else {},
        original_topology=topology,
        topology=dict(topology, world_size=1) if strategy == "bypass" else topology)
    migration.write_json(tmp_path / "plan.json", plan.to_dict())
    migration.write_json(tmp_path / "car.decision.json", decision)
    migration.write_json(tmp_path / "activate.json", dict(generation=1, iteration=2))
    migration.write_json(tmp_path / "fault.json", dict(generation=1, iteration=2, failed_ranks=[1]))
    for name, value in {"FTCCL_MIGRATION_DIR": str(tmp_path), "FTCCL_MIGRATION_FAULT_MODE": "1",
                        "FTCCL_MIGRATION_GENERATION": "0", "RANK": "0", "WORLD_SIZE": "2",
                        "MASTER_ADDR": "localhost", "MASTER_PORT": "30620"}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(sys, "argv", ["pretrain.py", "--num-distributed-optimizer-instances", "1"])
    cleanups, restored_rng = [], []

    class Store:
        def __init__(self, host, port, world_size, is_master, timeout, wait_for_workers):
            self.values = {}

        def set(self, key, value):
            self.values[key] = value

    def torch_load(path, **kwargs):
        with path.open("rb") as source:
            return pickle.load(source)

    torch = ModuleType("torch")
    torch.cuda = SimpleNamespace(empty_cache=lambda: None)
    torch.load = torch_load
    torch.save = pickle.dump
    dist = ModuleType("torch.distributed")
    dist.TCPStore = Store
    dist.PrefixStore = lambda prefix, store: store
    torch.distributed = dist
    c10d = ModuleType("torch.distributed.distributed_c10d")
    c10d._abort_process_group = lambda: cleanups.append("abort")
    for name, module in (("torch", torch), ("torch.distributed", dist),
                         ("torch.distributed.distributed_c10d", c10d)):
        monkeypatch.setitem(sys.modules, name, module)
    parallel = ModuleType("megatron.core.parallel_state")
    parallel.RankGenerator = RankGenerator
    monkeypatch.setitem(sys.modules, parallel.__name__, parallel)
    monkeypatch.setattr(megatron.core, "parallel_state", parallel)
    rerun = ModuleType("megatron.core.rerun_state_machine")
    rerun.destroy_rerun_state_machine = lambda: None
    monkeypatch.setitem(sys.modules, rerun.__name__, rerun)
    globals_module = ModuleType("megatron.training.global_vars")
    globals_module.unset_global_variables = lambda: None
    monkeypatch.setitem(sys.modules, globals_module.__name__, globals_module)
    training = ModuleType("megatron.training")
    training.get_args = lambda: args
    training.get_tensorboard_writer = lambda: None
    training.setup_model_and_optimizer = lambda: ([object()], object(), None)
    clock = [0.0]
    measured = []

    def train_step():
        clock[0] += 2
        return "step-result"

    training.train_step = train_step

    def callback(iteration, model, optimizer, opt_param_scheduler):
        clock[0] += 1
        return "callback-result"

    training.post_training_step_callbacks = callback
    calls = []

    def pretrain(store=None, inprocess_call_wrapper=None):
        calls.append(int(os.environ["FTCCL_MIGRATION_GENERATION"]))
        args.world_size = int(os.environ["WORLD_SIZE"])
        model, optimizer, scheduler = training.setup_model_and_optimizer()
        if not calls[-1] and trigger != "step":
            for iteration in ((4, 5) if trigger == "timing" else (4,)):
                training.train_step()
                args.iteration, args.consumed_train_samples = iteration, iteration * 2
                training.post_training_step_callbacks(iteration, model, optimizer, scheduler)
        training.train_step()  # Initial call unwinds at the confirmed fault.
        args.iteration += 1
        args.consumed_train_samples += 2
        training.post_training_step_callbacks(args.iteration, model, optimizer, scheduler)
        return "completed"

    training.pretrain = pretrain
    monkeypatch.setitem(sys.modules, "megatron.training", training)
    runtime = ModuleType("ftccl_megatron_patch.runtime")
    runtime._clear_device_mesh_cache = lambda: None
    runtime._destroy_model_parallel_for_recovery = lambda ps: cleanups.append("destroy")
    runtime._discover_training_modules = lambda: [training]
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    from ftccl_megatron_patch import car_session, car_worker, migration_fault
    monkeypatch.setattr(car_worker, "device_fingerprint", lambda: {"device": "unit-test"})
    def capture(args, *unused):
        clock[0] += 5
        return payload(args.iteration, args.consumed_train_samples)

    monkeypatch.setattr(migration_runtime, "capture", capture)
    monkeypatch.setattr(migration_runtime, "restore_rng", lambda p: restored_rng.append(p["state"].iteration))

    class Watcher:
        def __init__(self, *unused):
            self.detected = threading.Event()
            self.detected.set()

        def start(self):
            pass

        def check(self):
            return trigger == "step"

        def close(self):
            pass

    if trigger == "commit":
        release_watcher = threading.Event()
        entered_commit_wait = threading.Event()
        real_watcher = migration_fault.FaultWatcher

        class Detection(threading.Event):
            def wait(self, timeout=None):
                assert entered_commit_wait.is_set()
                release_watcher.set()
                return super().wait(timeout)

        class GatedWatcher(real_watcher):
            def __init__(self, root, plan, rank):
                super().__init__(root, plan, rank, interrupt=lambda: None)
                self.detected = Detection()

            def _watch(self):
                release_watcher.wait()
                super()._watch()

            def close(self):
                # On the broken path, stop before releasing the gated poll so
                # the test cannot pass through accidental watcher scheduling.
                if not self.detected.is_set():
                    self.stopped.set()
                release_watcher.set()
                super().close()
                assert (tmp_path / "interrupted.0.json").exists()

        original_wait = car_session.wait_for_commit

        def commit_wait(*args):
            result = original_wait(*args)
            assert result is False
            entered_commit_wait.set()
            return result

        monkeypatch.setattr(car_session, "wait_for_commit", commit_wait)
        monkeypatch.setattr(migration_fault, "FaultWatcher", GatedWatcher)
    else:
        monkeypatch.setattr(migration_fault, "FaultWatcher", Watcher)
    if trigger == "timing":
        monkeypatch.setattr(migration_runtime.time, "monotonic", lambda: clock[0])

        def timed_publish(*args):
            measured.append(args[5])
            publish_snapshot(*args)
            clock[0] += 7

        def timed_wait(root, iteration, timeout):
            clock[0] += 11
            return iteration == 4

        monkeypatch.setattr(car_worker, "publish_snapshot", timed_publish)
        monkeypatch.setattr(car_session, "wait_for_commit", timed_wait)
    migration_runtime.install_migration_runtime(car_mode=True)
    if strategy == "checkpoint":
        with pytest.raises(SystemExit) as exc:
            training.pretrain()
        assert exc.value.code == 75 and calls == [0]
        # A fresh checkpoint worker installs the wrapper at incarnation 1.
        training.pretrain = pretrain
        training.setup_model_and_optimizer = lambda: ([object()], object(), None)
        training.post_training_step_callbacks = callback
        training.train_step = lambda: "step-result"
        monkeypatch.setenv("FTCCL_MIGRATION_GENERATION", "1")
        migration_runtime.install_migration_runtime(car_mode=True)
    assert training.pretrain() == "completed"
    assert calls == [0, 1]
    source = decision["source_iteration"]
    assert restored_rng == [source]
    assert migration.read_json(tmp_path / "restored.0.json")["iteration"] == source
    assert migration.read_json(tmp_path / "progress.0.json")["iteration"] == source + 1
    assert os.environ["WORLD_SIZE"] == ("1" if strategy == "bypass" else "2")
    assert cleanups == ([] if strategy == "checkpoint" else ["destroy", "abort"])
    if trigger == "timing":
        assert measured == [3, 3]  # Exclude capture, publication and commit wait.
