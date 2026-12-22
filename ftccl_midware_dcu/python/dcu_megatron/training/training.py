# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Alias ``dcu_megatron.training.training`` to Megatron's training module."""

import sys
import megatron.training.training as _training

sys.modules[__name__] = _training
