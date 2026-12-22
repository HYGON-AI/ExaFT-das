# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Alias ``dcu_megatron.core.parallel_state`` to Megatron parallel_state."""

import sys
import megatron.core.parallel_state as _parallel_state

sys.modules[__name__] = _parallel_state
