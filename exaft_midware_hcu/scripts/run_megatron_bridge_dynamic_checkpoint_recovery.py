#!/usr/bin/env python3
"""Add opt-in ExaFT checkpoint recovery to an ordinary torchrun command."""

import os
from pathlib import Path
import sys


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
    from exaft_megatron_patch.recovery_strategies.Dynamic_Checkpoint.recovery import CONTROL_ENV, run_recovery_launcher

    root = Path(os.environ[CONTROL_ENV]).resolve(strict=True)
    if not root.is_dir() or (root / "latest-committed.json").exists() or any(root.glob("fault.*.json")):
        raise ValueError(f"Use a fresh recovery directory for this launch: {root}")
    os.environ[CONTROL_ENV] = str(root)
    run_recovery_launcher(root)


if __name__ == "__main__":
    main()
