#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
# One Slurm step and one container per host. Each FTCCL worker still has a separate agent.
set -euo pipefail
host=$1
device=$2
worker_dir=$3
run_dir=${worker_dir%/*}
case "$host" in
    "$WS_PRIMARY") first=0; generation=0 ;;
    "$WS_PEER") first=8; generation=0 ;;
    "$WS_SPARE") first=8; generation=1 ;;
    *) exit 2 ;;
esac
devices=(0 1 2 3 4 5 6 7)
if [[ $generation == 1 && $WS_CASE == cold ]]; then devices=("$((WS_VICTIM-first))"); fi
[[ "$worker_dir" == "$run_dir/g$generation-r$((first+device))" ]]
if [[ ${4-} == --inside ]]; then
    pids=()
    for i in "${devices[@]}"; do
        dir="$run_dir/g$generation-r$((first+i))"
        (
            export ROCR_VISIBLE_DEVICES=$i FTCCL_PHYSICAL_DEVICE=$i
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
[[ "$SLURM_JOB_ID" == "$FTCCL_JOB_ID" ]]
if [[ ${4-} != --on-node ]]; then
    # The supervisor receives each worker exit over TCP. For the shared launcher
    # wait for the step owner on this same host, avoiding cross-host NFS caching.
    step_rc="$run_dir/$host.node.rc"
    if [[ $device != "${devices[0]}" ]]; then
        while [[ ! -s "$step_rc" ]]; do sleep 0.25; done
        read -r rc < "$step_rc"
        exit "$rc"
    fi
    # Launch only after all requests on this host have been published by FTCCL.
    for i in "${devices[@]}"; do
        dir="$run_dir/g$generation-r$((first+i))"
        until [[ -f "$dir/output.log" && -s "$dir/request.json" ]]; do
            (( SECONDS < 60 )) || exit 3
            sleep 0.1
        done
    done
    rc=0
    srun --jobid="$FTCCL_JOB_ID" --job-name=ws-"$WS_CASE" --exact -N1 -n1 -c112 \
        --gres=dcu:Hygon:8 --mem=400G -w "$host" --cpu-bind=none --mpi=none --input=none \
        --immediate=30 --export=ALL "$0" "$host" "$device" "$worker_dir" --on-node \
        > "$run_dir/$host.node.log" 2>&1 || rc=$?
    printf '%d\n' "$rc" > "$step_rc.tmp"
    mv "$step_rc.tmp" "$step_rc"
    exit "$rc"
fi
[[ $(hostname -s) == "$host" ]]
[[ "$SLURM_STEP_GPUS" == 0-7 || "$SLURM_STEP_GPUS" == 0,1,2,3,4,5,6,7 ]]
printf 'host=%s job=%s step=%s HCU=%s\n' "$host" "$SLURM_JOB_ID" "$SLURM_STEP_ID" "$SLURM_STEP_GPUS"
docker image inspect --format '{{.Id}}' "$WS_IMAGE"
cards=(--device=/dev/kfd --device=/dev/mkfd)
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
for i in "${devices[@]}"; do date +%s%N > "$run_dir/g$generation-r$((first+i))/resource.ns"; done
container="ftccl-ws-$FTCCL_JOB_ID-$(basename "$(dirname "$run_dir")")-$(basename "$run_dir")-$host"
trap 'docker stop -t 5 "$container" >/dev/null 2>&1 || true' EXIT
trap 'exit 143' INT TERM
docker run --rm --init --pull=never --network host --hostname "$host" --name "$container" \
    --label "scnet.slurm-job=$SLURM_JOB_ID" --cpus=112 --memory=384g --shm-size=160g \
    --user "0:$(id -g)" --group-add 39 "${cards[@]}" \
    --mount type=bind,src=/opt/hyhal,dst=/opt/hyhal,readonly \
    --mount "type=bind,src=$WS_BRIDGE,dst=/workspace/bridge,readonly" \
    --mount "type=bind,src=$WS_CORE,dst=/workspace/bridge/3rdparty/Megatron-LM,readonly" \
    --mount "type=bind,src=$WS_MIDDLEWARE,dst=/opt/ftccl/libftccl_midware.so,readonly" \
    --mount "type=bind,src=$WS_MIDWARE,dst=/opt/ftccl/source,readonly" \
    --mount "type=bind,src=$run_dir,dst=$run_dir" --mount "type=bind,src=$WS_LEASES,dst=$WS_LEASES" \
    --mount "type=bind,src=$WS_CACHE,dst=/opt/hf-cache" --workdir /workspace/bridge \
    --env HOME=/tmp --env HF_HOME=/opt/hf-cache --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
    --env PYTHONNOUSERSITE=1 --env PYTHONDONTWRITEBYTECODE=1 --env PYTHONUNBUFFERED=1 --env OMP_NUM_THREADS=2 \
    --env PYTHONPATH=/workspace/bridge/src:/workspace/bridge/3rdparty/Megatron-LM \
    --env FTCCL_BRIDGE_MIDWARE_LIBRARY=/opt/ftccl/libftccl_midware.so \
    --env FTCCL_JOB_ID --env SLURM_JOB_ID --env SLURM_STEP_ID --env WS_CASE --env WS_VICTIM --env WS_INJECT_STEP \
    --env WS_PRIMARY --env WS_PEER --env WS_SPARE --env WS_TRACE_STEPS \
    --env PYTHON_EXEC=/opt/ftccl/source/experiments/warm_standby/observe.py \
    --env GLOO_SOCKET_IFNAME=eno1 --env NCCL_SOCKET_IFNAME=eno1 --env NCCL_IB_DISABLE=1 \
    --env NCCL_ALGO=Ring --env NCCL_PROTO=Simple --env CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    --env PYTHONHASHSEED=1234 --env ROCBLAS_DEFAULT_ATOMICS_MODE=0 \
    "$WS_IMAGE" bash /opt/ftccl/source/experiments/warm_standby/prepare_node.sh \
    "$host" "$device" "$worker_dir" --inside
