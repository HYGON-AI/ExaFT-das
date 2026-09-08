#!/usr/bin/env bash
# Source inside the training worker's environment, after platform setup.

FTCCL_MIDWARE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export FTCCL_ROOT="${FTCCL_ROOT:-$(cd "${FTCCL_MIDWARE_DIR}/.." && pwd)}"
export MEGATRON_HOME="${MEGATRON_HOME:-${FTCCL_ROOT}/Megatron-LM}"
export FTCCL_BACKEND_LIBRARY="${FTCCL_BACKEND_LIBRARY:-${FTCCL_FCCL_LIBRARY:-${FTCCL_HOME:-${FTCCL_ROOT}/custom-rccl-dtk-26.04/build_lxc}/librccl.so}}"
export FTCCL_FCCL_LIBRARY="${FTCCL_BACKEND_LIBRARY}"
export FTCCL_MIDWARE_LIBRARY="${FTCCL_MIDWARE_LIBRARY:-${FTCCL_ROOT}/ftccl_midware_dcu/build_lxc_hip/libftccl_midware.so}"
export FTCCL_ENABLE="${FTCCL_ENABLE:-1}"

# Device, network and model choices belong to the existing training setup.
export FTCCL_BYPASS_ENABLE="${FTCCL_BYPASS_ENABLE:-1}"
export FTCCL_DETECT_ENABLE="${FTCCL_DETECT_ENABLE:-1}"
export FTCCL_PATCH_ENABLE="${FTCCL_PATCH_ENABLE:-1}"
export FTCCL_RECOVERY_MODE="${FTCCL_RECOVERY_MODE:-hsdp}"
export FTCCL_BYPASS_DIR="${FTCCL_BYPASS_DIR:-/tmp/ftccl_bypass}"

export LD_LIBRARY_PATH="${FTCCL_BACKEND_LIBRARY%/*}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export LD_PRELOAD="${FTCCL_MIDWARE_LIBRARY}${LD_PRELOAD:+:${LD_PRELOAD}}"
export PYTHONPATH="${FTCCL_ROOT}/ftccl_midware_dcu/python:${MEGATRON_HOME}${PYTHONPATH:+:${PYTHONPATH}}"
