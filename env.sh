# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences

#!/usr/bin/env bash
# Activate the site's HCU/DTK, Python, and MPI environment before sourcing this
# file. Network interfaces and vendor plugins remain site configuration.

export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
hash -r

export FTCCL_ROOT="${FTCCL_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
export MEGATRON_HOME="${MEGATRON_HOME:-${FTCCL_ROOT}/Megatron-LM}"
export FTCCL_RCCL_HOME="${FTCCL_RCCL_HOME:-${FTCCL_ROOT}/custom-rccl-dtk-26.04/build}"
export FTCCL_RCCL_INCLUDE="${FTCCL_RCCL_INCLUDE:-${FTCCL_RCCL_HOME}/include}"
export FTCCL_RCCL_LIB="${FTCCL_RCCL_LIB:-${FTCCL_RCCL_HOME}}"
export LD_LIBRARY_PATH="${FTCCL_RCCL_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

export FTCCL_FCCL_LIBRARY="${FTCCL_FCCL_LIBRARY:-${FTCCL_RCCL_HOME}/librccl.so}"
export FTCCL_MIDWARE_LIBRARY="${FTCCL_MIDWARE_LIBRARY:-${FTCCL_ROOT}/ftccl_midware_dcu/build/libftccl_midware.so}"
export FTCCL_TEST_PYTHON="${FTCCL_TEST_PYTHON:-${PYTHON:-python3}}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

export NCCL_ALGO=Ring
export NCCL_PROTO=SIMPLE
export NCCL_CCLD_ENABLE=1
