#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Worker entry point for an explicitly enabled FTCCL Dynamic_Checkpoint run."""

import argparse
from pathlib import Path
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recovery-strategy", choices=("Dynamic_Checkpoint",), default="Dynamic_Checkpoint")
    parser.add_argument("recipe", type=Path, help="Megatron Bridge recipe with CLI config overrides")
    parser.add_argument("recipe_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.recipe.is_file():
        parser.error(f"Bridge recipe does not exist: {args.recipe}")

    # Add FTCCL after Python startup so its legacy sitecustomize is not activated.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
    from ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint import run_bridge_recipe

    run_bridge_recipe(args.recipe.resolve(), args.recipe_args)


if __name__ == "__main__":
    main()
