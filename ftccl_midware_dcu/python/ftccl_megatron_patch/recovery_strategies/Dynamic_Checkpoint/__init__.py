# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Explicit Megatron Bridge checkpoint integration for FTCCL."""

__all__ = ["DynamicCheckpointManager", "run_bridge_recipe"]


def __getattr__(name):
    if name in __all__:
        from . import strategy

        return getattr(strategy, name)
    raise AttributeError(name)
