# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
import importlib.util
from pathlib import Path
import signal
import sys
from unittest import mock


SCRIPT = Path(__file__).parents[1] / "scripts" / "run_megatron_hsdp_real_kill_demo.py"
HSDP_SMOKE_SCRIPT = Path(__file__).parents[1] / "scripts" / "run_hsdp_smoke.sh"
HSDP_SMOKE_SOURCE = Path(__file__).parents[1] / "tests" / "ftccl_hsdp_allreduce_smoke.cpp"
CMAKE_FILE = Path(__file__).parents[1] / "CMakeLists.txt"


def load_launcher():
    spec = importlib.util.spec_from_file_location("hsdp_launcher", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_training_command_uses_direct_megatron_entrypoint():
    launcher = load_launcher()
    args = launcher.create_parser().parse_args([
        "--train-iters", "10", "--tp", "2", "--ep", "2", "--num-experts", "4",
        "--num-distributed-optimizer-instances", "2", "--sequence-parallel", "--log-dir", "/tmp/hsdp-test",
    ])

    command = launcher.build_training_command(args, Path("/workspace/Megatron-LM"))

    assert command[1] == "/workspace/Megatron-LM/pretrain_gpt.py"
    assert "megatron.training.forward_recovery" not in " ".join(command)
    assert command[command.index("--expert-model-parallel-size") + 1] == "2"
    assert "--sequence-parallel" in command
    assert command[command.index("--num-experts") + 1] == "4"


def test_local_workers_use_environment_rendezvous(tmp_path):
    launcher = load_launcher()
    args = launcher.create_parser().parse_args(["--world-size", "2"])
    env = {"WORLD_SIZE": "2", "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "30900"}
    with mock.patch.object(launcher.subprocess, "Popen") as popen:
        _, logs = launcher.launch_local_ranks(
            args, command=["python3", "pretrain_gpt.py"], base_env=env,
            megatron_home=tmp_path, log_dir=tmp_path,
        )
    for log in logs.values():
        log.close()
    for rank, call in enumerate(popen.call_args_list):
        command = call.args[0]
        assert not {"--rank", "--world-size", "--dist-url"}.intersection(command)
        assert call.kwargs["env"] == dict(env, RANK=str(rank), LOCAL_RANK=str(rank), NODE_RANK="0")


def test_local_training_command_reuses_unfused_dcu_arguments():
    launcher = load_launcher()
    flags = {"--no-masked-softmax-fusion", "--no-bias-gelu-fusion",
             "--no-bias-dropout-fusion", "--no-rope-fusion", "--no-gradient-reduce-div-fusion"}
    for implementation in ("local", "transformer_engine"):
        args = launcher.create_parser().parse_args(["--transformer-impl", implementation])
        command = launcher.build_training_command(args, Path("/workspace/Megatron-LM"))
        assert flags.intersection(command) == (flags if implementation == "local" else set())


def test_hostfile_worker_uses_environment_rendezvous(tmp_path):
    launcher = load_launcher()
    worker = launcher.make_worker_script(
        ["python3", "pretrain_gpt.py"],
        {"WORLD_SIZE": "4", "MASTER_ADDR": "node-a", "MASTER_PORT": "30900"},
        tmp_path, tmp_path, tmp_path,
    ).read_text()
    assert "--rank " not in worker and "--world-size " not in worker and "--dist-url " not in worker
    assert "export RANK=${rank}" in worker
    assert "export WORLD_SIZE=4" in worker
    assert "export MASTER_ADDR=node-a" in worker


def test_local_host_commands_do_not_require_an_ssh_daemon():
    launcher = load_launcher()
    with mock.patch.object(launcher.socket, "gethostname", return_value="node-a"):
        for host, expected in (("node-a", ["bash", "-c", "command"]),
                               ("node-b", ["ssh", "node-b", "command"])):
            with mock.patch.object(launcher.subprocess, "run") as run:
                launcher.run_host_command(host, "command")
            run.assert_called_once_with(expected, check=True)


def test_mpi_launcher_keeps_survivors_after_expected_nonzero_exit(tmp_path):
    launcher = load_launcher()
    args = launcher.create_parser().parse_args(["--world-size", "2", "--hostfile", "hosts"])
    with (
        mock.patch.object(launcher.subprocess, "Popen") as popen,
        mock.patch.object(launcher, "wait_for_remote_rank_handles", return_value={}),
    ):
        _, _, log = launcher.launch_hostfile_ranks(
            args, command=["python3", "pretrain_gpt.py"], base_env={},
            sync_dir=tmp_path, log_dir=tmp_path, project_root=tmp_path,
            host_entries=(("node-a", 2),),
        )
    log.close()
    assert popen.call_args.kwargs["env"]["PRTE_MCA_state_base_error_non_zero_exit"] == "0"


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

    procs = {rank: launcher.RankHandle(rank, proc=Process(rank)) for rank in (2, 3)}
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


def test_hsdp_physical_smoke_supports_multi_node_hostfile():
    source = HSDP_SMOKE_SCRIPT.read_text()

    assert "--hostfile" in source
    assert 'env_file="${repo_root}/env.sh"' in source
    assert '"ppr:${slots_per_node}:node"' in source
    assert "expected_passes=" in source
    assert "HSDP_SMOKE_PASS" in source


def test_hsdp_physical_smoke_broadcasts_unique_id_with_mpi():
    source = HSDP_SMOKE_SOURCE.read_text()
    cmake = CMAKE_FILE.read_text()

    assert "MPI_Bcast" in source
    assert "MPI::MPI_CXX" in cmake
    assert "nccl_unique_id.bin" not in source


def test_hsdp_mpi_smoke_victims_finalize_normally():
    source = HSDP_SMOKE_SCRIPT.read_text()

    assert "FTCCL_BYPASS_VICTIM_MODE=noop" in source


def test_hsdp_physical_smoke_supports_continuous_generations():
    source = HSDP_SMOKE_SCRIPT.read_text()
    binary = HSDP_SMOKE_SOURCE.read_text()

    assert "--failure-events" in source
    assert "--replica-size" in source
    assert "FTCCL_HSDP_REPLICA_PLAN generation=" in source
    assert "FTCCL_HSDP_CONTINUOUS_PASS" in source
    assert "activeRanks" in binary
    assert "ncclCommInitRank" in binary
    assert "current_index" in binary
