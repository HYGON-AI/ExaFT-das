# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
# Loaded by the launcher. Keep the outer Slurm PATH untouched.
: "${FT_HOME:?run start.sh}"
export NK_INSTALL="$FT_HOME/runtime/slurm" NK_MUNGE="$FT_HOME/runtime/munge"
export WS_MODEL="$FT_HOME/model"
export WS_BRIDGE="$FT_HOME/Megatron-bridge-das"
export WS_CORE="$WS_BRIDGE/3rdparty/Megatron-LM"
export WS_CM="$FT_HOME/stack/cm"
export WS_MIDWARE="$(cd "$FT_HOME/../.." && pwd -P)"
export WS_MIDDLEWARE="$FT_HOME/runtime/libftccl_midware.so"
