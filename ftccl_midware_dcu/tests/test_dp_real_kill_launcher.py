# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
from pathlib import Path


SCRIPT = Path(__file__).with_name("run_megatron_real_kill_demo.py")
MIDDLEWARE_SOURCE = Path(__file__).parents[1] / "src" / "ftccl_midware.cpp"
SMOKE_SCRIPT = Path(__file__).parents[1] / "scripts" / "run_smoke.sh"


def test_launcher_preserves_compatibility_training_script_entrypoint():
    source = SCRIPT.read_text()

    assert 'repo / "examples/llama/train_llama3.2_1b.sh"' in source
    assert "pretrain_gpt.py" not in source


def test_dp_bypass_does_not_use_nfs_rank_barriers():
    source = MIDDLEWARE_SOURCE.read_text()

    assert 'waitRanks("prepare"' not in source
    assert 'waitRanks("activate"' not in source


def test_smoke_loads_central_environment_and_validates_pass_count():
    source = SMOKE_SCRIPT.read_text()

    assert 'env_file="${repo_root}/env.sh"' in source
    assert "source \"'\"${env_file}\"'\"" in source
    assert "FTCCL_RCCL_HOME" in source
    assert "expected_passes=" in source
    assert "actual_passes=" in source
    assert "SMOKE_PASS" in source
