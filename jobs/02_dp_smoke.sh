#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

ftccl_stage "dp-smoke"
hostfile="$(ftccl_write_hostfile)"
runner="${FTCCL_MIDWARE_DIR}/scripts/run_smoke.sh"
ftccl_require_file "${runner}"

bash "${runner}" \
  --hostfile "${hostfile}" \
  --build-dir "${FTCCL_BUILD_DIR}" \
  --sync-dir "${FTCCL_RUN_ROOT}/sync/dp-normal"

bash "${runner}" \
  --hostfile "${hostfile}" \
  --build-dir "${FTCCL_BUILD_DIR}" \
  --sync-dir "${FTCCL_RUN_ROOT}/sync/dp-bypass" \
  --bypass

bash "${runner}" \
  --hostfile "${hostfile}" \
  --build-dir "${FTCCL_BUILD_DIR}" \
  --sync-dir "${FTCCL_RUN_ROOT}/sync/dp-detect" \
  --detect
