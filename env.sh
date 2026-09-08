
#!/usr/bin/env bash
# Activate the site's DCU/DTK, Python, and MPI environment before sourcing this
# file. Network interfaces and vendor plugins remain site configuration.

export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
hash -r

export FTCCl_ROOT="${FTCCl_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
export FTCCL_ROOT="${FTCCL_ROOT:-${FTCCl_ROOT}}"
export MEGATRON_HOME="${MEGATRON_HOME:-${FTCCl_ROOT}/Megatron-LM}"
export FTCCl_RCCL_HOME=${FTCCl_ROOT}/custom-rccl-dtk-26.04/build_lxc
export FTCCl_RCCL_INCLUDE=${FTCCl_RCCL_HOME}/include
export FTCCl_RCCL_LIB=${FTCCl_RCCL_HOME}
export LD_LIBRARY_PATH=${FTCCl_RCCL_LIB}:${LD_LIBRARY_PATH:-}

export FTCCL_FCCL_LIBRARY=${FTCCl_RCCL_HOME}/librccl.so
export FTCCL_MIDWARE_LIBRARY=${FTCCl_ROOT}/ftccl_midware_dcu/build_lxc_hip/libftccl_midware.so
export FTCCL_TEST_PYTHON="${FTCCL_TEST_PYTHON:-${PYTHON:-python3}}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

export NCCL_ALGO=Ring
export NCCL_PROTO=SIMPLE
export NCCL_CCLD_ENABLE=1
