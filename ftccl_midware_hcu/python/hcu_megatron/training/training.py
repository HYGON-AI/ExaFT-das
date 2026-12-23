"""Alias ``hcu_megatron.training.training`` to Megatron's training module."""

import sys
import megatron.training.training as _training

sys.modules[__name__] = _training
