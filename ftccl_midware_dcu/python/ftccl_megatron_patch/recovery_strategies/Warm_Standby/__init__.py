# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Opt-in resident workers for Megatron Bridge."""

from .strategy import WarmStandby

__all__ = ["WarmStandby"]
