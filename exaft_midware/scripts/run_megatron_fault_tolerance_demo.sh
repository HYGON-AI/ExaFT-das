#!/usr/bin/env bash
set -euo pipefail

log_file="${1:-/tmp/exaft_megatron_patch.log}"
midware_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
world_size="${EXAFT_MEGATRON_NPROC_PER_NODE:-8}"
dead_rank="${EXAFT_BYPASS_DEAD_RANK:-7}"
sync_dir="${EXAFT_BYPASS_DIR:-/tmp/exaft_megatron_demo.$$}"

mkdir -p "${sync_dir}"
"${midware_dir}/scripts/exaft_bypassctl.py" \
  --sync-dir "${sync_dir}" request \
  --rank "${dead_rank}" \
  --world-size "${world_size}" \
  --generation 1 \
  --source manual \
  --reason megatron-demo

cd "${MEGATRON_HOME:-/workspace/Megatron-LM}"

EXAFT_BYPASS_DIR="${sync_dir}" \
TRAIN_ITERS="${TRAIN_ITERS:-3}" \
EVAL_ITERS="${EVAL_ITERS:-0}" \
EXAFT_LOG_LEVEL="${EXAFT_LOG_LEVEL:-1}" \
EXAFT_PATCH_LOG_LEVEL="${EXAFT_PATCH_LOG_LEVEL:-1}" \
EXAFT_BYPASS_MIN_COMM_ORDINAL="${EXAFT_BYPASS_MIN_COMM_ORDINAL:-2}" \
EXAFT_BYPASS_VICTIM_MODE="${EXAFT_BYPASS_VICTIM_MODE:-noop}" \
EXAFT_PATCH_GLOBAL_BATCH_SIZE_AFTER_BYPASS="${EXAFT_PATCH_GLOBAL_BATCH_SIZE_AFTER_BYPASS:-126}" \
EXAFT_PATCH_GRAD_COMPENSATION="${EXAFT_PATCH_GRAD_COMPENSATION:-survivor_global_batch}" \
timeout "${EXAFT_MEGATRON_TIMEOUT_SEC:-300s}" \
  torchrun --standalone --nproc-per-node "${world_size}" --no-python examples/llama/train_llama3.2_1b.sh > "${log_file}" 2>&1

required_patterns=(
  "rank 7 entering logical victim mode=noop"
  "bypass complete: survivorRank=0 survivorCount=7"
  "activated survivor training view generation=1"
  "dataloader rebuilt generation=1 dp_rank=0 dp_size=7"
  "iteration        3/       3"
  "[after training is done]"
)

for pattern in "${required_patterns[@]}"; do
  if ! grep -Fq "${pattern}" "${log_file}"; then
    echo "missing expected pattern: ${pattern}" >&2
    echo "log: ${log_file}" >&2
    exit 1
  fi
done

echo "FTCCL_MEGATRON_DEMO_PASS log=${log_file}"
