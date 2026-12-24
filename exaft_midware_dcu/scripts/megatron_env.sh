#!/usr/bin/env bash
# Source inside the training worker's environment, after platform setup.

EXAFT_MIDWARE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export EXAFT_ROOT="${EXAFT_ROOT:-$(cd "${EXAFT_MIDWARE_DIR}/.." && pwd)}"
export MEGATRON_HOME="${MEGATRON_HOME:-${EXAFT_ROOT}/Megatron-LM}"
export EXAFT_BACKEND_LIBRARY="${EXAFT_BACKEND_LIBRARY:-${EXAFT_FCCL_LIBRARY:-${EXAFT_HOME:-${EXAFT_ROOT}/custom-rccl-dtk-26.04/build}/librccl.so}}"
export EXAFT_FCCL_LIBRARY="${EXAFT_BACKEND_LIBRARY}"
export EXAFT_MIDWARE_LIBRARY="${EXAFT_MIDWARE_LIBRARY:-${EXAFT_ROOT}/exaft_midware_dcu/build/libexaft_midware.so}"
export EXAFT_ENABLE="${EXAFT_ENABLE:-1}"

# Device, network and model choices belong to the existing training setup.
export EXAFT_BYPASS_ENABLE="${EXAFT_BYPASS_ENABLE:-1}"
export EXAFT_DETECT_ENABLE="${EXAFT_DETECT_ENABLE:-1}"
export EXAFT_PATCH_ENABLE="${EXAFT_PATCH_ENABLE:-1}"
export EXAFT_RECOVERY_MODE="${EXAFT_RECOVERY_MODE:-hsdp}"
export EXAFT_BYPASS_DIR="${EXAFT_BYPASS_DIR:-/tmp/exaft_bypass}"

export LD_LIBRARY_PATH="${EXAFT_BACKEND_LIBRARY%/*}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export LD_PRELOAD="${EXAFT_MIDWARE_LIBRARY}${LD_PRELOAD:+:${LD_PRELOAD}}"
export PYTHONPATH="${EXAFT_ROOT}/exaft_midware_dcu/python:${MEGATRON_HOME}${PYTHONPATH:+:${PYTHONPATH}}"
