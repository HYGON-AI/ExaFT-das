#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
set -euo pipefail

action=$1
ftccl=$2
bridge=$3
core=$4
run=$5
here=$(cd -- "$(dirname -- "$0")" && pwd)
stage5=${here%/*}
job=${SLURM_JOB_ID:?Start the coordinator inside the assigned Slurm job}
mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
node_count=${FTCCL_STAGE7_NODES:-2}
if [[ "$node_count" == 1 ]]; then
    nodes=("${SLURMD_NODENAME:-$(hostname -s)}")
fi
[[ "${#nodes[@]}" == "$node_count" ]]
node_list=$(IFS=,; printf '%s' "${nodes[*]}")

export TZ=Asia/Shanghai FTCCL_TEST_NODES="$node_count" FTCCL_TEST_MASTER="${nodes[0]}"
export GLOO_SOCKET_IFNAME=eno1 NCCL_SOCKET_IFNAME=eno1 NCCL_IB_DISABLE=1
unset FTCCL_TEST_STAGE6 FTCCL_DYNAMIC_CONTROL_CONFIG FTCCL_TEST_FAULT FTCCL_TEST_FAULT_PLAN FTCCL_TEST_WRITE_DELAY FTCCL_TEST_REFERENCE

allocation=(--jobid="$job" --overlap --exact --nodes="$node_count" --ntasks="$node_count"
    --ntasks-per-node=1 --nodelist="$node_list" --immediate=30 --input=none)
train() {
    local case_name=$1
    local steps=${2:-120}
    local batch=4
    local -a pipeline=()
    if [[ "$node_count" == 2 ]]; then
        batch=8
        pipeline=(model.transformer.pipeline_model_parallel_size=2 model.transformer.num_layers=4)
    fi
    srun "${allocation[@]}" --job-name="$case_name" --cpus-per-task=24 --gres=dcu:Hygon:2 \
        --output="$run/$case_name-%j-%s.%N.out" --error="$run/$case_name-%j-%s.%N.err" \
        bash "$stage5/run_stage5.sh" "$ftccl" "$bridge" "$core" "$run" "$case_name" 2 "$steps" "$batch" "${pipeline[@]}"
}

capture() {
    local name=$1
    export FTCCL_STAGE7_CAPTURE="$run/captures/$name"
    mkdir -p "$FTCCL_STAGE7_CAPTURE"
    srun "${allocation[@]}" --job-name=stage7-native-monitor --cpus-per-task=2 --gres=dcu:Hygon:8 \
        bash "$here/capture_node.sh"
    python3 -B "$here/publish_cluster_telemetry.py" --cm-source "$run/cm-source" \
        --captures "$FTCCL_STAGE7_CAPTURE" --work-dir "$case_dir/cm-data"
}

case "$action" in
    fixed)
        if [[ ! -d "$run/hf-cache/hub" ]]; then
            mkdir -p "$run/hf-cache"
            cp -a "${FTCCL_TEST_HF_CACHE:?}/." "$run/hf-cache/"
        fi
        train fixed-stage7
        ;;
    dynamic|online)
        case_name=dynamic-stage7
        steps=120
        prepare_args=()
        if [[ "$action" == online ]]; then
            case_name=dynamic-stage7-online
            steps=240
            prepare_args=(--online-only)
        else
            test -r "$run/fixed-stage7/result.json"
            export FTCCL_TEST_REFERENCE=/bench/fixed-stage7
        fi
        python3 -B "$here/trial.py" prepare "$run" "${prepare_args[@]}"
        case_dir="$run/$case_name"
        base_rate=175
        if [[ "$node_count" == 1 ]]; then base_rate=210; fi
        python3 -B "$here/trial.py" seed "$case_dir" --base-rate="$base_rate"
        train "$case_name" "$steps" &
        trainer=$!
        (
            set -e
            python3 -B "$here/trial.py" wait "$case_dir" fallback
            mv "$case_dir/cause-labels.pending" "$case_dir/cause-labels.json"
            capture live-initial
            python3 -B "$here/trial.py" wait "$case_dir" hardware
            producer="$run/cm-source/node_blacklist_manager.py"
            python3 -B "$here/trial.py" scores "$case_dir" "$producer" "${nodes[@]}"
            python3 -B "$here/trial.py" wait "$case_dir" healthy
            capture live-updated
            python3 -B "$here/trial.py" scores "$case_dir" "$producer" "${nodes[@]}" --fault-node "${nodes[0]}"
            python3 -B "$here/trial.py" wait "$case_dir" updated
        ) >"$case_dir/publisher.log" 2>&1 &
        publisher=$!
        train_status=0
        wait "$trainer" || train_status=$?
        touch "$case_dir/training-exited"
        publisher_status=0
        wait "$publisher" || publisher_status=$?
        printf 'training=%s publisher=%s\n' "$train_status" "$publisher_status"
        (( train_status == 0 && publisher_status == 0 ))
        python3 -B "$here/trial.py" verify "$case_dir"
        ;;
    *) exit 2 ;;
esac
