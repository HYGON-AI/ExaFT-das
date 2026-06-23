#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

ftccl_stage "megatron-hsdp-no-kill"
runner="${FTCCL_MIDWARE_DIR}/scripts/run_megatron_hsdp_real_kill_demo.py"
ftccl_require_file "${runner}"

python "${runner}" \
  --world-size "${FTCCL_WORLD_SIZE:-8}" \
  --tp 1 --pp 1 --cp 1 --ep 1 \
  --num-distributed-optimizer-instances "${FTCCL_HSDP_INSTANCES:-4}" \
  --train-iters "${FTCCL_NO_KILL_ITERS:-4}" \
  --no-kill \
  --master-port "${FTCCL_NO_KILL_PORT:-30620}" \
  --timeout-seconds 900 \
  --sync-dir "${FTCCL_RUN_ROOT}/sync/megatron-no-kill" \
  --log-dir "${FTCCL_RUN_ROOT}/logs/megatron-no-kill"
