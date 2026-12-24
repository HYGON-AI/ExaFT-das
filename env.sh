
#!/usr/bin/env bash
# Activate the site's HCU/DTK, Python, and MPI environment before sourcing this
# file. Network interfaces and vendor plugins remain site configuration.

export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
hash -r

export EXAFT_ROOT="${EXAFT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
export MEGATRON_HOME="${MEGATRON_HOME:-${EXAFT_ROOT}/Megatron-LM}"
export EXAFT_RCCL_HOME="${EXAFT_RCCL_HOME:-${EXAFT_ROOT}/custom-rccl-dtk-26.04/build}"
export EXAFT_RCCL_INCLUDE="${EXAFT_RCCL_INCLUDE:-${EXAFT_RCCL_HOME}/include}"
export EXAFT_RCCL_LIB="${EXAFT_RCCL_LIB:-${EXAFT_RCCL_HOME}}"
export LD_LIBRARY_PATH="${EXAFT_RCCL_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

export EXAFT_FCCL_LIBRARY="${EXAFT_FCCL_LIBRARY:-${EXAFT_RCCL_HOME}/librccl.so}"
export EXAFT_MIDWARE_LIBRARY="${EXAFT_MIDWARE_LIBRARY:-${EXAFT_ROOT}/exaft_midware_hcu/build/libexaft_midware.so}"
export EXAFT_TEST_PYTHON="${EXAFT_TEST_PYTHON:-${PYTHON:-python3}}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

export NCCL_ALGO=Ring
export NCCL_PROTO=SIMPLE
export NCCL_CCLD_ENABLE=1
