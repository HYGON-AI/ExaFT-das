#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="${EXAFT_ROOT:-$(cd "${script_dir}/../.." && pwd)}"
source "${repo_root}/env.sh"

export EXAFT_HSDP_RECOVERY_STRATEGY=migrate
export EXAFT_TRANSFORMER_IMPL="${EXAFT_TRANSFORMER_IMPL:-local}"
export EXAFT_NORMALIZATION="${EXAFT_NORMALIZATION:-RMSNorm}"
export EXAFT_NO_PERSIST_LAYER_NORM=1
export EXAFT_UNTIE_EMBEDDINGS_AND_OUTPUT_WEIGHTS=1
export EXAFT_NO_KILL_ITERS="${EXAFT_MIGRATION_TRAIN_ITERS:-12}"
export EXAFT_REAL_KILL_ITERS="${EXAFT_NO_KILL_ITERS}"
run_root="${EXAFT_RUN_ROOT:-${repo_root}/runs/jobs/${SLURM_JOB_ID:-manual}}/migration-e2e-$(date +%Y%m%d_%H%M%S)-$$"
mkdir -p "${run_root}"

EXAFT_RUN_ROOT="${run_root}/control-launch" EXAFT_MIGRATION_RUN_DIR="${run_root}/control" \
  bash "${script_dir}/run_megatron_hsdp_multinode.sh" --no-kill --verify-state "$@"
EXAFT_RUN_ROOT="${run_root}/fault-launch" EXAFT_MIGRATION_RUN_DIR="${run_root}/fault" \
  bash "${script_dir}/run_megatron_hsdp_multinode.sh" --verify-state --compare-with "${run_root}/control" "$@"
