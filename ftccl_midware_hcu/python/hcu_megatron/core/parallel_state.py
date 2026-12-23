"""Alias ``hcu_megatron.core.parallel_state`` to Megatron parallel_state."""

import sys
import megatron.core.parallel_state as _parallel_state

sys.modules[__name__] = _parallel_state
