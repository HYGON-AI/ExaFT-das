#!/usr/bin/env bash
set -euo pipefail

local_ranks=$1
end=$2
batch=$3
shift 3
root=$EXAFT_VALIDATION_DIR
validation=/opt/validation/experiments/dynamic_checkpoint
export EXAFT_VERIFY_CONTENT=fingerprint
export NCCL_ALGO=Ring CUBLAS_WORKSPACE_CONFIG=:4096:8
config=(model.deterministic_mode=true checkpoint.most_recent_k=3 checkpoint.save_rng_state_per_dp_rank=true "$@")
EXAFT_VALIDATION_DIR="$root/continuous" bash "$validation/train_case.sh" "$local_ranks" "$end" "$batch" "${config[@]}"
EXAFT_VALIDATION_DIR="$root/before_restart" EXAFT_LAST_SAVE=4 \
    bash "$validation/train_case.sh" "$local_ranks" "$end" "$batch" "${config[@]}" train.exit_interval=4
EXAFT_VALIDATION_DIR="$root/after_restart" EXAFT_FIRST_SAVE=6 \
    bash "$validation/train_case.sh" "$local_ranks" "$end" "$batch" "${config[@]}" \
    checkpoint.load="$root/before_restart/checkpoints" checkpoint.ckpt_step=4
python3 "$validation/compare_precision.py" "$root" "$local_ranks" "$end"
