#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="${FTCCL_ROOT:-$(cd "${script_dir}/../.." && pwd)}"
source "${repo_root}/env.sh"

export FTCCL_HSDP_RECOVERY_STRATEGY=migrate
export FTCCL_TRANSFORMER_IMPL="${FTCCL_TRANSFORMER_IMPL:-local}"
export FTCCL_NORMALIZATION="${FTCCL_NORMALIZATION:-RMSNorm}"
export FTCCL_NO_PERSIST_LAYER_NORM=1
export FTCCL_UNTIE_EMBEDDINGS_AND_OUTPUT_WEIGHTS=1
export FTCCL_NO_KILL_ITERS="${FTCCL_MIGRATION_TRAIN_ITERS:-12}"
export FTCCL_REAL_KILL_ITERS="${FTCCL_NO_KILL_ITERS}"
run_root="${FTCCL_RUN_ROOT:-${repo_root}/runs/jobs/${SLURM_JOB_ID:-manual}}/migration-e2e-$(date +%Y%m%d_%H%M%S)-$$"
mkdir -p "${run_root}"

FTCCL_RUN_ROOT="${run_root}/control-launch" FTCCL_MIGRATION_RUN_DIR="${run_root}/control" \
  bash "${script_dir}/run_megatron_hsdp_multinode.sh" --no-kill --verify-state "$@"
FTCCL_RUN_ROOT="${run_root}/fault-launch" FTCCL_MIGRATION_RUN_DIR="${run_root}/fault" \
  bash "${script_dir}/run_megatron_hsdp_multinode.sh" --verify-state --compare-with "${run_root}/control" "$@"
