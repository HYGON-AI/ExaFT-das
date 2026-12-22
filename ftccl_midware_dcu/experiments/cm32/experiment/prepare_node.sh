#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
# One Slurm step and one container per host. Each FTCCL worker still has a separate agent.
set -euo pipefail
host=$1
[[ "$host" != unassigned ]]
device=$2
worker_dir=$3
run_dir=${worker_dir%/*}
IFS=, read -ra trainers <<< "$NK_TRAIN"
if [[ "$host" == "$WS_SPARE" ]]; then
    first=248; generation=1
else
    generation=0
    for n in "${!trainers[@]}"; do
        if [[ "$host" == "${trainers[n]}" ]]; then first=$((8*n)); break; fi
    done
fi
devices=(0 1 2 3 4 5 6 7)
[[ "$worker_dir" == "$run_dir/g$generation-r$((first+device))" ]]
if [[ ${4-} == --inside ]]; then
    pids=()
    for i in "${devices[@]}"; do
        dir="$run_dir/g$generation-r$((first+i))"
        (
            export ROCR_VISIBLE_DEVICES=$i FTCCL_PHYSICAL_DEVICE=$i
            if (( first+i == 206 )); then
                export LD_PRELOAD="/opt/ws7/blas_trace.so${LD_PRELOAD:+ $LD_PRELOAD}"
            fi
            echo "job=$SLURM_JOB_ID step=$SLURM_STEP_ID host=$host device=$i"
            status=0
            python3 /opt/ftccl/source/scripts/run_megatron_bridge_warm_standby.py \
                --recovery-strategy Warm_Standby --node-dir "$dir" || status=$?
            printf '%d\n' "$status" > "$dir/agent.tmp"
            mv "$dir/agent.tmp" "$dir/agent.rc"
        ) >> "$dir/output.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
    exit 0
fi
[[ "$NK_OUTER" == "$NK_CTL_JOB" && "$SLURM_CONF" == "$NK_ROOT/slurm.conf" ]]
host_job=$(awk -v n="$host" '$1==n {print $2}' "$NK_ROOT/placement.tsv")
[[ "$host_job" =~ ^[0-9]+$ ]]
[[ "$(command -v srun)" == "$NK_INSTALL/bin/srun" && "$FTCCL_JOB_ID" == "$NK_FIRST" ]]
if [[ $# == 3 ]]; then
    [[ "$SLURM_JOB_ID" == "$FTCCL_JOB_ID" ]]
    rcfile="$run_dir/$host.node.rc"
    if (( device != 0 )); then
        until [[ -s $rcfile ]]; do (( SECONDS < 5600 )) || exit 5; sleep .3; done
        exit "$(cat "$rcfile")"
    fi
    trap 'printf "%d\n" "$?" > "$rcfile.tmp"; mv "$rcfile.tmp" "$rcfile"' EXIT
    for i in "${devices[@]}"; do
        d="$run_dir/g$generation-r$((first+i))"
        until [[ -s $d/request.json && -f $d/output.log ]]; do (( SECONDS < 120 )) || exit 3; sleep .1; done
    done
    unset SLURM_JOB_NODELIST SLURM_NODELIST SLURM_JOB_NUM_NODES SLURM_NNODES SLURM_JOB_GPUS
    unset SLURM_NTASKS SLURM_NPROCS SLURM_NTASKS_PER_NODE SLURM_TASKS_PER_NODE SLURM_JOB_CPUS_PER_NODE
    unset SLURM_CPUS_PER_TASK SLURM_CPUS_PER_GPU SLURM_TRES_PER_TASK SLURM_EXACT SLURM_MEM_PER_NODE
    unset SRUN_KILL_BAD_EXIT SLURM_NO_KILL
    node_step() {
        local job=$1 phase=$2
        local -a cmd=("$NK_INSTALL/bin/srun" --jobid="$job" --no-kill --whole --immediate=80
            -N1 -n1 -w "$host" --gres=gpu:Hygon:8 --mpi=none --input=none --cpu-bind=none
            --export=ALL "$0" "$host" "$device" "$worker_dir" "$phase")
        echo "$(date -Ins) ${cmd[*]}"
        "${cmd[@]}"
    }
    exec >> "$run_dir/$host.node.log" 2>&1
    if [[ $host == "$WS_SPARE" && $WS_CASE == warm ]]; then
        node_step "$WS_DONOR" prewarm
        date -Ins > "$run_dir/prewarm-step.done"
        until [[ -s $run_dir/transfer.done ]]; do
            [[ ! -f $run_dir/g1-r248/cancel && $SECONDS -lt 4700 ]] || exit 8
            sleep .1
        done
        [[ "$(cat "$run_dir/transfer.done")" == "$FTCCL_JOB_ID" ]]
        node_step "$FTCCL_JOB_ID" attach
    else
        node_step "$FTCCL_JOB_ID" train
    fi
    exit 0
fi
[[ $(hostname -s) == "$host" && "$SLURM_STEP_GPUS" =~ ^(0-7|0,1,2,3,4,5,6,7)$ ]]
container="ftccl-$(basename "$(dirname "$NK_ROOT")")-$(basename "$NK_ROOT")-$host"
echo "$(date -Ins) host=$host phase=$4 job=$SLURM_JOB_ID step=$SLURM_STEP_ID HCU=$SLURM_STEP_GPUS"
if [[ $4 == attach ]]; then
    [[ "$host" == "$WS_SPARE" && "$SLURM_JOB_ID" == "$FTCCL_JOB_ID" ]]
    [[ "$(docker inspect --format '{{index .Config.Labels "ftccl.inner"}}' "$container")" == "$NK_ROOT" ]]
    [[ "$(docker inspect --format '{{.Id}} {{.State.Pid}} {{.State.Running}}' "$container")" == "$(cat "$run_dir/ready-container")" ]]
    printf '{"host":"%s","job":"%s","step":"%s","ns":%s}\n' "$host" "$SLURM_JOB_ID" "$SLURM_STEP_ID" "$(date +%s%N)" > "$run_dir/attach.tmp"
    [[ -f "$NK_ROOT/attach.json" && ! -s "$NK_ROOT/attach.json" ]]
    cat "$run_dir/attach.tmp" > "$NK_ROOT/attach.json"
    rc=$(docker wait "$container")
    [[ "$rc" == 0 ]]
    exit 0
fi
mode=(--rm)
if [[ $4 == prewarm ]]; then
    [[ "$host" == "$WS_SPARE" && "$SLURM_JOB_ID" == "$WS_DONOR" ]]
    mode=(-d)
else
    [[ $4 == train && "$SLURM_JOB_ID" == "$FTCCL_JOB_ID" ]]
fi
cards=(--device=/dev/kfd --device=/dev/mkfd --device=/dev/infiniband/rdma_cm)
for i in {0..3}; do
    [[ $(cat /sys/class/infiniband/shca_$i/ports/1/state) == "4: ACTIVE" ]]
    cards+=(--device="/dev/infiniband/uverbs$i")
done
for i in {0..7}; do
    render=renderD$((128+i))
    sys=/sys/class/drm/$render/device
    node=("$sys"/drm/card[0-9]*)
    [[ ${#node[@]} -eq 1 && $(cat "$sys/gpu_busy_percent") == 0 ]]
    [[ $(cat "$sys/mem_info_vram_used") -lt 67108864 ]]
    card=/dev/dri/${node[0]##*/}
    [[ -c "$card" && -c /dev/dri/$render ]]
    cards+=(--device="/dev/dri/$render" --device="$card" --group-add "$(stat -c %g /dev/dri/$render)")
done
for i in "${devices[@]}"; do
    dir="$run_dir/g$generation-r$((first+i))"
    until [[ -s "$dir/request.json" ]]; do (( SECONDS < 120 )) || exit 11; sleep .2; done
    date +%s%N > "$dir/resource.ns"
done
docker run "${mode[@]}" --init --pull=never --network host --hostname "$host" --name "$container" \
    --label "ftccl.inner=$NK_ROOT" --label "ftccl.original=$FTCCL_JOB_ID" --label "scnet.slurm-job=$host_job" --cpus=112 --memory=384g --shm-size=160g \
    --user "0:$(id -g)" --group-add "$FT_DEVICE_GID" "${cards[@]}" \
    --mount "type=bind,src=$FT_HYHAL,dst=/opt/hyhal,readonly" \
    --mount "type=bind,src=$WS_BRIDGE,dst=/workspace/bridge,readonly" \
    --mount "type=bind,src=$WS_CORE,dst=/workspace/bridge/3rdparty/Megatron-LM,readonly" \
    --mount "type=bind,src=$WS_MIDDLEWARE,dst=/opt/ftccl/libftccl_midware.so,readonly" \
    --mount "type=bind,src=$WS_MIDWARE,dst=/opt/ftccl/source,readonly" \
    --mount "type=bind,src=$NK_KIT/observe.py,dst=/opt/ftccl/source/experiments/warm_standby/observe.py,readonly" \
    --mount "type=bind,src=$NK_KIT/prepare_node.sh,dst=/opt/ftccl/source/experiments/warm_standby/prepare_node.sh,readonly" \
    --mount "type=bind,src=$run_dir,dst=$run_dir" --mount "type=bind,src=$WS_LEASES,dst=$WS_LEASES" \
    --mount "type=bind,src=$NK_CHECKPOINT,dst=$run_dir/checkpoints" \
    --mount "type=bind,src=$NK_TRACE,dst=/ws-traces" \
    --mount "type=bind,src=$NK_KIT,dst=/opt/ws7,readonly" \
    --mount "type=bind,src=$WS_MODEL,dst=/opt/deepseek-llm-7b-base,readonly" --workdir /workspace/bridge \
    --env HOME=/tmp --env HF_HOME=/tmp/hf-cache --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
    --env PYTHONNOUSERSITE=1 --env PYTHONDONTWRITEBYTECODE=1 --env PYTHONUNBUFFERED=1 --env OMP_NUM_THREADS=2 --env CUDA_DEVICE_MAX_CONNECTIONS=1 \
    --env PYTHONPATH=/workspace/bridge/src:/workspace/bridge/3rdparty/Megatron-LM \
    --env FTCCL_BRIDGE_MIDWARE_LIBRARY=/opt/ftccl/libftccl_midware.so \
    --env FTCCL_JOB_ID --env SLURM_JOB_ID --env SLURM_STEP_ID --env WS_ACCUM --env WS_CASE --env WS_INJECT_STEP \
    --env NK_TRAIN --env WS_PRIMARY --env WS_PEER --env WS_SPARE \
    --env PYTHON_EXEC=/opt/ftccl/source/experiments/warm_standby/observe.py \
    --env GLOO_SOCKET_IFNAME="$FT_NET_IF" --env NCCL_SOCKET_IFNAME="$FT_NET_IF" --env NCCL_IB_DISABLE=0 \
    --ulimit memlock=-1:-1 --env NCCL_NET_PLUGIN=shca --env NCCL_PLUGIN_P2P=ib \
    --env NCCL_IB_HCA=shca_0:1,shca_1:1,shca_2:1,shca_3:1 --env NCCL_P2P_DISABLE=1 \
    --env NCCL_DEBUG=INFO --env NCCL_DEBUG_SUBSYS=NET \
    --env NCCL_ALGO=Ring --env NCCL_PROTO=Simple --env CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    --env NVTE_USE_HIPBLASLT=1 --env PYTHONHASHSEED=1234 --env ROCBLAS_DEFAULT_ATOMICS_MODE=0 \
    "$WS_IMAGE" bash /opt/ftccl/source/experiments/warm_standby/prepare_node.sh \
    "$host" "$device" "$worker_dir" --inside

if [[ $4 == prewarm ]]; then
    docker inspect --format '{{.Id}} {{.State.Pid}} {{.State.Running}}' "$container" > "$run_dir/ready-container"
fi
