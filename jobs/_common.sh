#!/usr/bin/env bash
set -euo pipefail

FTCCL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FTCCL_MIDWARE_DIR="${FTCCL_ROOT}/ftccl_midware_dcu"

if [[ -z "${SLURM_JOB_ID:-}" || -z "${SLURM_JOB_NODELIST:-}" ]]; then
  echo "run this script inside an active Slurm allocation" >&2
  exit 2
fi

source "${FTCCL_ROOT}/env.sh"

export FTCCL_HOME="${FTCCl_RCCL_HOME}"
export MEGATRON_HOME="${MEGATRON_HOME:-/public/home/scnethpc26107/sdr/Megatron-LM}"

FTCCL_BUILD_DIR="${FTCCL_BUILD_DIR:-${FTCCL_MIDWARE_DIR}/build_lxc_hip}"
FTCCL_RUN_ROOT="${FTCCL_RUN_ROOT:-${FTCCL_ROOT}/runs/jobs/${SLURM_JOB_ID}}"
FTCCL_SLOTS_PER_NODE="${FTCCL_SLOTS_PER_NODE:-8}"

mkdir -p \
  "${FTCCL_RUN_ROOT}/hostfiles" \
  "${FTCCL_RUN_ROOT}/logs" \
  "${FTCCL_RUN_ROOT}/sync"

ftccl_write_hostfile() {
  local hostfile="${FTCCL_RUN_ROOT}/hostfiles/hosts"
  : > "${hostfile}"
  while IFS= read -r node; do
    printf '%s slots=%s\n' "${node}" "${FTCCL_SLOTS_PER_NODE}" >> "${hostfile}"
  done < <(scontrol show hostnames "${SLURM_JOB_NODELIST}")
  printf '%s\n' "${hostfile}"
}

ftccl_require_file() {
  if [[ ! -f "$1" ]]; then
    echo "required file not found: $1" >&2
    exit 2
  fi
}

ftccl_stage() {
  printf '\n[%s] stage=%s job=%s nodes=%s\n' \
    "$(date '+%F %T')" "$1" "${SLURM_JOB_ID}" "${SLURM_JOB_NODELIST}"
}
