# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "run_megatron_real_kill_demo.py"


def test_launcher_preserves_compatibility_training_script_entrypoint():
    source = SCRIPT.read_text()

    assert 'repo / "examples/llama/train_llama3.2_1b.sh"' in source
    assert "pretrain_gpt.py" not in source
