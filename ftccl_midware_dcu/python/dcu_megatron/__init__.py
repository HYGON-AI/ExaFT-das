# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Compatibility namespace for HCU Megatron entrypoints.

The original HCU Megatron tree imports ``dcu_megatron.megatron_adaptor`` for
side effects.  In this middleware layout the recovery patch is installed by
``sitecustomize``; this package keeps the entrypoint importable and aliases the
HCU module names used by older launchers back to Megatron's runtime modules.
"""

from . import megatron_adaptor

__all__ = ["megatron_adaptor"]
