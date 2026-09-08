"""Compatibility namespace for DCU Megatron entrypoints.

The original DCU Megatron tree imports ``dcu_megatron.megatron_adaptor`` for
side effects.  In this middleware layout the recovery patch is installed by
``sitecustomize``; this package keeps the entrypoint importable and aliases the
DCU module names used by older launchers back to Megatron's runtime modules.
"""

from . import megatron_adaptor

__all__ = ["megatron_adaptor"]
