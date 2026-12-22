# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
import importlib.util
import itertools
from pathlib import Path
import sys


SCRIPT = Path(__file__).parents[1] / "experiments" / "run_megatron_hsdp_stress_matrix.py"


def load_runner():
    spec = importlib.util.spec_from_file_location("hsdp_stress_matrix", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_matrix_is_the_complete_binary_cartesian_product():
    runner = load_runner()

    cases = runner.matrix_cases()

    assert len(cases) == 16
    assert {(case.tp, case.pp, case.cp, case.ep) for case in cases} == set(
        itertools.product((1, 2), repeat=4)
    )
    assert {case.code for case in cases if not case.recoverable} == {
        "2221",
        "2212",
        "2222",
    }


def test_small_phase_has_baselines_and_balanced_recovery_repeats():
    runner = load_runner()

    runs = runner.small_run_specs(repeats=5)

    baselines = [run for run in runs if run.kind == "baseline"]
    recovery = [run for run in runs if run.kind == "recovery"]
    no_redundancy = [run for run in runs if run.kind == "no_redundancy"]
    assert len(baselines) == 16
    assert len(recovery) == 65
    assert len(no_redundancy) == 3
    assert all(run.train_iters == 20 and run.no_kill for run in baselines)
    assert all(run.train_iters == 50 and run.no_kill for run in no_redundancy)

    runs_1111 = [run for run in recovery if run.case.code == "1111"]
    assert len(runs_1111) == 5
    assert all(run.failure_events == 3 for run in runs_1111)

    for code in ("1112", "2112", "1212", "1122", "2122", "1222"):
        modes = [run.closure_mode for run in recovery if run.case.code == code]
        assert modes == ["strict", "strict", "strict", "expand", "expand"]


def test_sequence_parallel_is_only_an_ep_tp_companion():
    runner = load_runner()

    cases = runner.matrix_cases()

    for case in cases:
        assert case.sequence_parallel is (case.tp > 1 and case.ep > 1)


def test_tp_pp_dp_mapping_is_disabled_with_context_parallelism():
    runner = load_runner()

    invalid = [
        case.code
        for case in runner.matrix_cases()
        if case.cp > 1 and case.use_tp_pp_dp_mapping
    ]

    assert invalid == []


def test_large_phase_uses_fixed_model_and_representative_topologies():
    runner = load_runner()

    runs = runner.large_run_specs()

    assert [run.case.code for run in runs] == ["2211", "2122", "1222", "2222"]
    assert [run.no_kill for run in runs] == [False, False, False, True]
    for run in runs:
        assert run.train_iters == 20
        assert run.model == runner.LARGE_MODEL


def test_launcher_command_contains_parameters_but_no_recovery_semantics(tmp_path):
    runner = load_runner()
    run = next(
        item
        for item in runner.small_run_specs(repeats=5)
        if item.kind == "recovery"
        and item.case.code == "1212"
        and item.closure_mode == "strict"
    )

    command = runner.build_launcher_command(
        run,
        launcher=Path("/repo/scripts/run_megatron_hsdp_real_kill_demo.py"),
        world_size=8,
        master_port=34000,
        run_dir=tmp_path / run.name,
    )
    rendered = " ".join(command)

    assert "--tp 1 --pp 2 --cp 1 --ep 2" in rendered
    assert "--num-experts 4" in rendered
    assert "--untie-embeddings-and-output-weights" in command
    assert "--failure-replica random" in rendered
    assert "--failure-delays" not in command
    assert "--replica-closure-mode strict" in rendered
    assert "failed-ranks" not in rendered
    assert "survivors" not in rendered


def test_result_parser_records_failure_and_recovery_metrics(tmp_path):
    runner = load_runner()
    run = next(
        item
        for item in runner.small_run_specs()
        if item.kind == "recovery" and item.case.code == "2111"
    )
    rank_dir = tmp_path / "ranks"
    rank_dir.mkdir()
    (rank_dir / "rank0.log").write_text(
        "recoverable collective error at iteration=17\n"
        "HSDP generation=1 shrinking 8->4 failed=[4, 5, 6, 7]\n"
    )
    output = (
        "sampled_delay=1.250000s physical_failed=[4, 5, 6, 7]\n"
        "generation=1 recovery_latency=2.750000s\n"
    )

    result = runner._parse_run_result(run, tmp_path, output)

    assert result["sampled_delays_seconds"] == [1.25]
    assert result["physical_failed_ranks"] == [[4, 5, 6, 7]]
    assert result["fault_iterations"] == [17]
    assert result["shrink"] == [[8, 4]]
    assert result["recovery_latencies_seconds"] == [2.75]


def test_resume_reads_completed_runs_and_preserves_failed_attempts(tmp_path):
    runner = load_runner()
    summary = tmp_path / "summary.jsonl"
    summary.write_text('{"name":"small_1111_baseline"}\n{"name":"small_2111_baseline"}\n')
    failed_dir = tmp_path / "small_1111_recovery_01"
    failed_dir.mkdir()

    assert runner.completed_run_names(summary) == {
        "small_1111_baseline",
        "small_2111_baseline",
    }
    assert runner.available_run_dir(failed_dir) == tmp_path / "small_1111_recovery_01_retry_01"


def test_port_search_skips_an_unavailable_master_and_control_pair(monkeypatch):
    runner = load_runner()
    monkeypatch.setattr(
        runner,
        "_port_pair_available",
        lambda port: port == 34004,
    )

    assert runner.find_free_port_pair(34000) == 34004
