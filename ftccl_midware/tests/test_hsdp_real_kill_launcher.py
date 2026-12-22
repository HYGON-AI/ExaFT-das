# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
import importlib.util
from pathlib import Path
import signal
import sys
from types import SimpleNamespace
from unittest import mock


SCRIPT = Path(__file__).parents[1] / "scripts" / "run_megatron_hsdp_real_kill_demo.py"


def load_launcher():
    spec = importlib.util.spec_from_file_location("hsdp_launcher", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_training_command_uses_direct_megatron_entrypoint():
    launcher = load_launcher()
    args = SimpleNamespace(
        num_layers=2,
        hidden_size=128,
        ffn_hidden_size=512,
        num_attention_heads=4,
        seq_length=64,
        vocab_size=4096,
        train_iters=10,
        tp=2,
        pp=1,
        cp=1,
        ep=2,
        num_experts=4,
        num_distributed_optimizer_instances=2,
        sequence_parallel=True,
        use_tp_pp_dp_mapping=False,
        untie_embeddings_and_output_weights=False,
        log_dir="/tmp/hsdp-test",
    )

    command = launcher.build_training_command(args, Path("/workspace/Megatron-LM"))

    assert command[1] == "/workspace/Megatron-LM/pretrain_gpt.py"
    assert "megatron.training.forward_recovery" not in " ".join(command)
    assert command[command.index("--expert-model-parallel-size") + 1] == "2"
    assert "--sequence-parallel" in command
    assert command[command.index("--num-experts") + 1] == "4"


def test_failure_plan_uses_middleware_rank_spaces():
    launcher = load_launcher()
    request = {
        "generation": 2,
        "failed_ranks": [2, 3],
        "physical_failed_ranks": [4, 5],
        "survivors": [0, 1, 4, 5],
    }

    plan = launcher.read_canonical_plan(request, expected_generation=2)

    assert plan.current_failed_ranks == (2, 3)
    assert plan.physical_failed_ranks == (4, 5)
    assert plan.survivors == (0, 1, 4, 5)


def test_active_processes_excludes_ranks_killed_by_prior_events():
    launcher = load_launcher()
    procs = {rank: object() for rank in range(8)}

    active = launcher.active_processes(procs, {2, 3})

    assert tuple(active) == (0, 1, 4, 5, 6, 7)


def test_random_delay_uses_twice_the_recent_iteration_median():
    launcher = load_launcher()
    rng = mock.Mock()
    rng.uniform.return_value = 3.25

    delay = launcher.sample_random_delay((1.0, 100.0, 2.0), rng)

    assert delay == 3.25
    rng.uniform.assert_called_once_with(0.0, 4.0)


def test_kill_is_published_only_after_every_victim_exits(tmp_path):
    launcher = load_launcher()
    events = []
    exit_codes = {2: None, 3: None}

    class Process:
        def __init__(self, rank):
            self.rank = rank
            self.pid = 1000 + rank

        def poll(self):
            return exit_codes[self.rank]

    procs = {2: Process(2), 3: Process(3)}
    plan = launcher.CanonicalPlan(1, (2, 3), (2, 3), (0, 1, 4, 5, 6, 7))

    def killpg(pid, sig):
        rank = pid - 1000
        events.append(("kill", rank, sig))
        exit_codes[rank] = -signal.SIGKILL

    def write_atomic(path, text):
        if path.name == "trigger":
            assert all(exit_codes[rank] == -signal.SIGKILL for rank in (2, 3))
        events.append(("write", path.name, text))

    with (
        mock.patch.object(launcher.os, "getpgid", side_effect=lambda pid: pid),
        mock.patch.object(launcher.os, "killpg", side_effect=killpg),
        mock.patch.object(launcher, "write_atomic", side_effect=write_atomic),
    ):
        launcher.kill_replica_and_publish(
            plan,
            procs,
            tmp_path,
            timeout_seconds=1,
        )

    trigger_index = next(
        index for index, event in enumerate(events) if event[:2] == ("write", "trigger")
    )
    kill_indices = [index for index, event in enumerate(events) if event[0] == "kill"]
    assert kill_indices
    assert max(kill_indices) < trigger_index


def test_recovery_armed_must_match_the_canonical_plan():
    launcher = load_launcher()
    plan = launcher.CanonicalPlan(2, (2, 3), (4, 5), (0, 1, 4, 5))
    armed = {
        "generation": 2,
        "failed_ranks": [2, 3],
        "physical_failed_ranks": [4, 5],
        "iteration_durations": [0.8, 1.0, 1.2],
        "topology_hash": "topology-v2",
    }

    metadata = launcher.read_recovery_armed(armed, plan)

    assert metadata.iteration_durations == (0.8, 1.0, 1.2)
    assert metadata.topology_hash == "topology-v2"

    armed["physical_failed_ranks"] = [6, 7]
    with mock.patch.object(launcher, "time"):
        try:
            launcher.read_recovery_armed(armed, plan)
        except ValueError as exc:
            assert "physical failed ranks" in str(exc)
        else:
            raise AssertionError("stale recovery_armed metadata was accepted")


def test_pending_request_is_published_before_waiting_for_middleware_ready():
    source = SCRIPT.read_text()
    request = source.index("subprocess.run(ctl_command, check=True)")
    middleware_ready = source.index('"middleware_ready"')

    assert request < middleware_ready
