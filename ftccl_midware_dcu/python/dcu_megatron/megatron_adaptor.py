# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""HCU Megatron adaptor compatibility shim.

FTCCl's middleware installs the actual training/recovery hooks from
``sitecustomize``.  This module keeps legacy HCU Megatron entrypoints importable
and applies HCU startup adjustments that used to live in the machine-local
``dcu_megatron`` adaptor tree.
"""

from __future__ import annotations

import os


def _disable_cuda_fused_kernel_build() -> None:
    """Skip Megatron legacy CUDA fused-kernel JIT on HCU.

    Megatron imports ``megatron.legacy.fused_kernels`` during training startup
    and its ``load()`` path assumes CUDA_HOME/nvcc.  HCU training uses the
    unfused fallback path, so the adaptor makes this optional CUDA build a no-op
    unless explicitly re-enabled.
    """
    if os.environ.get("FTCCL_DCU_DISABLE_CUDA_FUSED_KERNELS", "1") == "0":
        return
    try:
        from megatron.legacy import fused_kernels
    except Exception:
        return

    def _noop_load(args):
        return None

    fused_kernels.load = _noop_load


_disable_cuda_fused_kernel_build()
