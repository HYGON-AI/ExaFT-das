#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
set -euo pipefail

repo=$1
bridge=$2
core=$3
run=$4
case_name=$5
cards=$6
steps=$7
batch=$8
shift 8
here=$(cd -- "$(dirname -- "$0")" && pwd)
export FTCCL_TEST_STAGE5=1
export FTCCL_DYNAMIC_PROFILE_DIR="/bench/$case_name/profile"
if [[ $case_name != fixed* ]]; then
    export FTCCL_DYNAMIC_CONTROL_CONFIG=/opt/validation/experiments/dynamic_checkpoint/stage5_control.json
    if [[ -r "$run/$case_name/controller.json" ]]; then
        export FTCCL_DYNAMIC_CONTROL_CONFIG="/bench/$case_name/controller.json"
    fi
fi
if [[ -r "$run/$case_name/faults.json" ]]; then
    export FTCCL_TEST_FAULT_PLAN="/bench/$case_name/faults.json"
fi

exec bash "$here/compute.sh" "$repo" "$bridge" "$core" "$run" "$case_name" "$cards" "$steps" "$batch" \
    model.deterministic_mode=true checkpoint.ckpt_assume_constant_structure=true \
    checkpoint.most_recent_k=3 checkpoint.save_rng_state_per_dp_rank=true \
    model.vocab_size=4096 tokenizer.vocab_size=4096 \
    model.seq_length=128 dataset.seq_length=128 \
    model.transformer.hidden_size=256 model.transformer.ffn_hidden_size=1024 \
    model.transformer.num_layers=2 model.transformer.num_attention_heads=4 \
    model.transformer.num_query_groups=2 model.transformer.kv_channels=64 \
    model.disable_bf16_reduced_precision_matmul=true ddp.overlap_param_gather=false \
    optimizer.overlap_param_gather=false "scheduler.lr_decay_iters=$steps" \
    'model.transformer.attention_backend={_target_:megatron.core.transformer.enums.AttnBackend,_args_:[4],_call_:true,_name_:local}' \
    "$@"
