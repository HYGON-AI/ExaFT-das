#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

ftccl_stage "megatron-dp-real-kill"
runner="${FTCCL_MIDWARE_DIR}/scripts/run_megatron_dcu_kill_iter3_5iter.py"
ftccl_require_file "${runner}"

python "${runner}" \
  --np "${FTCCL_WORLD_SIZE:-8}" \
  --kill-rank "${FTCCL_DP_KILL_RANK:-7}" \
  --pause-iter 3 \
  --train-iters 5 \
  --master-port "${FTCCL_DP_KILL_PORT:-30640}" \
  --timeout-sec 900 \
  --work-root "${FTCCL_RUN_ROOT}/dp-megatron" \
  --megatron-dir "${MEGATRON_HOME}" \
  --midware-dir "${FTCCL_MIDWARE_DIR}"
