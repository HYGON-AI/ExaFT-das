#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
# Run on a Slurm compute node with a separate, already assigned pool of workers.
set -euo pipefail
: "${SLURM_JOB_ID:?}" "${WS_BRIDGE:?}" "${WS_CORE:?}" "${WS_MIDDLEWARE:?}" "${WS_CACHE:?}" "${WS_IMAGE:?}"
mode=$1
output=$2
primary=$3
peer=$4
spare=$5
dir=$(cd "$(dirname "$0")" && pwd)
export WS_MIDWARE="$(cd "$dir/../.." && pwd)"
export WS_LEASES="$WS_MIDWARE/../runs/standby-leases"
mkdir -p "$WS_LEASES"
allocated=$(squeue --noheader --jobs="$SLURM_JOB_ID" --format='%N')
pool=$(scontrol show hostnames "$allocated")
for node in "$primary" "$peer" "$spare"; do
    grep -Fxq "$node" <<<"$pool"
done
export WS_CASE=$mode
case "$mode" in
    warm) flags=() ;;
    cold|baseline) flags=(--cold-start) ;;
    *) exit 2 ;;
esac
if [[ ${WS_CARDS:-1} == 8 ]]; then
    [[ "$primary" != "$peer" && "$primary" != "$spare" && "$peer" != "$spare" ]]
    for host in "$primary" "$peer"; do
        for card in {0..7}; do flags+=(--worker "$host:$card"); done
    done
    for card in {0..7}; do flags+=(--standby "$((8+card))@$spare:$card"); done
    export WS_VICTIM=11 WS_INJECT_STEP=9 WS_PRIMARY=$primary WS_PEER=$peer WS_SPARE=$spare
    config=llama_1b.yaml
    prepare=prepare_node.sh
elif [[ ${WS_CARDS:-1} == 1 ]]; then
    flags+=(--worker "$primary:0" --worker "$peer:0" --standby "1@$spare:0")
    config=llama.yaml
    prepare=prepare.sh
else
    exit 2
fi
if [[ $mode == baseline ]]; then export WS_VICTIM=-1; fi
exec bash "$WS_MIDWARE/scripts/run_megatron_hsdp_multinode.sh" \
    --recovery-strategy Warm_Standby "${flags[@]}" \
    --prepare-script "$dir/$prepare" --master-port 42632 \
    --ready-timeout 600 --activation-timeout 120 --heartbeat-timeout 45 \
    --run-dir "$output" --lease-dir "$WS_LEASES" \
    /workspace/bridge/tutorials/recipes/llama/02_pretrain_with_yaml.py \
    --config-file "/opt/ftccl/source/experiments/warm_standby/$config" \
    'model.transformer.attention_backend={_target_:megatron.core.transformer.enums.AttnBackend,_args_:[4],_call_:true,_name_:local}'
