#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

ftccl_stage "hsdp-smoke"
runner="${FTCCL_MIDWARE_DIR}/scripts/run_hsdp_smoke.sh"
ftccl_require_file "${runner}"
hostfile="$(ftccl_write_hostfile)"

bash "${runner}" \
  --hostfile "${hostfile}" \
  --build-dir "${FTCCL_BUILD_DIR}" \
  --sync-dir "${FTCCL_RUN_ROOT}/sync/hsdp-normal"

bash "${runner}" \
  --hostfile "${hostfile}" \
  --build-dir "${FTCCL_BUILD_DIR}" \
  --sync-dir "${FTCCL_RUN_ROOT}/sync/hsdp-bypass" \
  --failed-ranks "${FTCCL_HSDP_FAILED_RANKS:-2,3}" \
  --bypass
