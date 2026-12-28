#!/usr/bin/env bash
# The supervisor calls this once per process. The Slurm step owns the container.
set -euo pipefail
host=$1
device=$2
worker_dir=$3
if [[ ${4:-} != --on-node ]]; then
    : "${FT_GRES_TYPE:?Set FT_GRES_TYPE to the Slurm resource name and optional model without a count}"
    [[ "$SLURM_JOB_ID" == "$EXAFT_JOB_ID" ]]
    exec srun --jobid="$EXAFT_JOB_ID" --exact --nodes=1 --ntasks=1 --cpus-per-task=16 \
        --gres="${FT_GRES_TYPE}:1" --nodelist="$host" --cpu-bind=none --mpi=none --input=none --immediate=45 \
        --export=ALL "$0" "$host" "$device" "$worker_dir" --on-node
fi

[[ $(hostname -s) == "$host" && "$SLURM_JOB_ID" == "$EXAFT_JOB_ID" ]]
[[ "$device" == 0 && "${SLURM_STEP_GPUS:-0}" == "$device" ]]
date +%s%N > "$worker_dir/resource.ns"
printf 'job=%s step=%s host=%s device=%s\n' "$SLURM_JOB_ID" "$SLURM_STEP_ID" "$host" "$device"
sys=/sys/class/drm/renderD128/device
cards=("$sys"/drm/card[0-9]*)
[[ ${#cards[@]} -eq 1 && $(cat "$sys/gpu_busy_percent") == 0 ]]
[[ $(cat "$sys/mem_info_vram_used") -lt 67108864 ]]
card=/dev/dri/${cards[0]##*/}
[[ -c "$card" && -c /dev/dri/renderD128 ]]
docker image inspect --format '{{.Id}}' "$WS_IMAGE"
run_dir=${worker_dir%/*}
container="exaft-ws-$EXAFT_JOB_ID-$(basename "$run_dir")-$(basename "$worker_dir")"
trap 'docker stop -t 5 "$container" >/dev/null 2>&1 || true' EXIT
trap 'exit 143' TERM INT
docker run --rm --init --pull=never --network host --hostname "$host" --name "$container" \
    --label "scnet.slurm-job=$SLURM_JOB_ID" --cpus=16 --memory=64g --shm-size=32g \
    --user "0:$(id -g)" --group-add 39 --group-add "$(stat -c %g /dev/dri/renderD128)" \
    --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri/renderD128 --device="$card" \
    --mount type=bind,src=/opt/hyhal,dst=/opt/hyhal,readonly \
    --mount "type=bind,src=$WS_BRIDGE,dst=/workspace/bridge,readonly" \
    --mount "type=bind,src=$WS_CORE,dst=/workspace/bridge/3rdparty/Megatron-LM,readonly" \
    --mount "type=bind,src=$WS_MIDDLEWARE,dst=/opt/exaft/libexaft_midware.so,readonly" \
    --mount "type=bind,src=$WS_MIDWARE,dst=/opt/exaft/source,readonly" \
    --mount "type=bind,src=$run_dir,dst=$run_dir" --mount "type=bind,src=$WS_LEASES,dst=$WS_LEASES" \
    --mount "type=bind,src=$WS_CACHE,dst=/opt/hf-cache" --workdir /workspace/bridge \
    --env HOME=/tmp --env HF_HOME=/opt/hf-cache --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
    --env PYTHONNOUSERSITE=1 --env PYTHONDONTWRITEBYTECODE=1 --env PYTHONUNBUFFERED=1 --env OMP_NUM_THREADS=2 \
    --env PYTHONPATH=/workspace/bridge/src:/workspace/bridge/3rdparty/Megatron-LM \
    --env EXAFT_BRIDGE_MIDWARE_LIBRARY=/opt/exaft/libexaft_midware.so \
    --env EXAFT_JOB_ID --env EXAFT_PHYSICAL_DEVICE="$device" --env SLURM_JOB_ID --env SLURM_STEP_ID \
    --env WS_VICTIM --env WS_INJECT_STEP --env PYTHON_EXEC=/opt/exaft/source/experiments/warm_standby/observe.py \
    --env GLOO_SOCKET_IFNAME=eno1 --env NCCL_SOCKET_IFNAME=eno1 --env NCCL_IB_DISABLE=1 \
    --env NCCL_ALGO=Ring --env CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    "$WS_IMAGE" python3 /opt/exaft/source/scripts/run_megatron_bridge_warm_standby.py \
        --recovery-strategy Warm_Standby --node-dir "$worker_dir"
