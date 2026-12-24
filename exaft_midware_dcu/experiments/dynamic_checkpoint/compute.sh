#!/usr/bin/env bash
set -euo pipefail

ftccl=$1
bridge=$2
core=$3
run=$4
case_name=$5
world_per_node=$6
steps=$7
batch=$8
shift 8
middleware="${EXAFT_TEST_MIDDLEWARE:?}"
image="${EXAFT_TEST_IMAGE:?}"
here=$(cd -- "$(dirname -- "$0")" && pwd)
entry=train_case.sh
if [[ "$case_name" == T5 ]]; then
    entry=compare_resume.sh
fi
nodes=${EXAFT_TEST_NODES:-1}
node_rank=${SLURM_NODEID:-0}
port=$((24000 + SLURM_STEP_ID % 10000))
mkdir -p "$run/$case_name"
mkdir -p "$run/hf-cache"
if [[ ! -d "$run/hf-cache/hub" ]]; then
    cp -a "${EXAFT_TEST_HF_CACHE:?}/." "$run/hf-cache/"
fi

mapfile -t gpus < <(python3 -c '
import re, sys
for part in sys.argv[1].split(","):
    assert re.fullmatch(r"[0-7](-[0-7])?", part), part
    endpoints = list(map(int, part.split("-")))
    print(*range(endpoints[0], endpoints[-1]+1), sep="\n")
' "${SLURM_STEP_GPUS:?}")
[[ ${#gpus[@]} -eq "$world_per_node" ]]
devices=(--device=/dev/kfd --device=/dev/mkfd)
for gpu in "${gpus[@]}"; do
    render="/dev/dri/renderD$((128 + gpu))"
    sys="/sys/class/drm/${render##*/}/device"
    cards=("$sys"/drm/card[0-9]*)
    [[ ${#cards[@]} -eq 1 ]]
    card="/dev/dri/${cards[0]##*/}"
    busy=$(cat "$sys/gpu_busy_percent")
    used=$(cat "$sys/mem_info_vram_used")
    printf 'node=%s job=%s step=%s dcu=%s busy=%s vram_bytes=%s/%s\n' \
        "$(hostname -s)" "$SLURM_JOB_ID" "$SLURM_STEP_ID" "$gpu" "$busy" "$used" "$(cat "$sys/mem_info_vram_total")"
    [[ -c "$render" && -c "$card" && "$busy" == 0 && "$used" -lt 67108864 ]]
    devices+=(--device="$render" --device="$card" --group-add "$(stat -c %g "$render")")
done
/opt/hyhal/bin/hy-smi --showpids
docker image inspect --format 'Image={{.Id}} tags={{.RepoTags}}' "$image"
sha256sum "$middleware"
network=()
if [[ -n ${GLOO_SOCKET_IFNAME:-} ]]; then
    network+=(--env GLOO_SOCKET_IFNAME)
fi
if [[ -n ${NCCL_SOCKET_IFNAME:-} ]]; then
    network+=(--env NCCL_SOCKET_IFNAME)
fi

container="ftccl-verify-${SLURM_JOB_ID}-${SLURM_STEP_ID}-${SLURM_NODEID}"
trap 'docker stop -t 10 "$container" >/dev/null 2>&1 || true' EXIT
trap 'exit 143' TERM INT
docker run --pull=never --rm --init --name "$container" --network host \
    --label "scnet.slurm-job=$SLURM_JOB_ID" --hostname "$(hostname -s)" \
    --cpus="${SLURM_CPUS_PER_TASK:-12}" \
    --memory="${EXAFT_TEST_MEMORY:-80g}" --shm-size="${EXAFT_TEST_SHM:-48g}" --user 0 --group-add 39 \
    --group-add "$(id -g)" "${devices[@]}" \
    --mount type=bind,src=/opt/hyhal,dst=/opt/hyhal,readonly \
    --mount "type=bind,src=$bridge,dst=/workspace/Megatron-bridge-das,readonly" \
    --mount "type=bind,src=$core,dst=/workspace/Megatron-bridge-das/3rdparty/Megatron-LM,readonly" \
    --mount "type=bind,src=$ftccl,dst=/workspace/ExaFT,readonly" \
    --mount "type=bind,src=$here/../..,dst=/opt/validation,readonly" \
    --mount "type=bind,src=$middleware,dst=/opt/exaft/libexaft_midware.so,readonly" \
    --mount "type=bind,src=$run,dst=/bench" \
    --mount "type=bind,src=$run/hf-cache,dst=/opt/hf-cache" \
    --workdir /workspace/Megatron-bridge-das \
    --env HOME=/tmp --env HF_HOME=/opt/hf-cache --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
    --env PYTHONNOUSERSITE=1 --env PYTHONDONTWRITEBYTECODE=1 --env PYTHONUNBUFFERED=1 --env OMP_NUM_THREADS=2 \
    --env PYTHONPATH=/workspace/Megatron-bridge-das/src:/workspace/Megatron-bridge-das/3rdparty/Megatron-LM \
    --env EXAFT_BRIDGE_MIDWARE_LIBRARY=/opt/exaft/libexaft_midware.so \
    --env EXAFT_VALIDATION_DIR="/bench/$case_name" \
    --env EXAFT_DYNAMIC_PROFILE_DIR="${EXAFT_DYNAMIC_PROFILE_DIR:-}" \
    --env EXAFT_DYNAMIC_CONTROL_CONFIG="${EXAFT_DYNAMIC_CONTROL_CONFIG:-}" \
    --env EXAFT_DYNAMIC_PROFILE_RESERVE_BYTES="${EXAFT_DYNAMIC_PROFILE_RESERVE_BYTES:-2147483648}" \
    --env EXAFT_TEST_NODES="$nodes" --env EXAFT_TEST_NODE_RANK="$node_rank" \
    --env EXAFT_TEST_MASTER="${EXAFT_TEST_MASTER:-127.0.0.1}" --env EXAFT_TEST_PORT="$port" \
    --env EXAFT_TEST_FAULT="${EXAFT_TEST_FAULT:-}" --env EXAFT_TEST_VICTIM="${EXAFT_TEST_VICTIM:-1}" \
    --env EXAFT_TEST_STAGE5="${EXAFT_TEST_STAGE5:-}" \
    --env EXAFT_TEST_STAGE6="${EXAFT_TEST_STAGE6:-}" \
    --env SLURM_JOB_ID --env SLURM_STEP_ID --env SLURMD_NODENAME \
    --env EXAFT_TEST_FAULT_PLAN="${EXAFT_TEST_FAULT_PLAN:-}" --env EXAFT_TEST_WRITE_DELAY="${EXAFT_TEST_WRITE_DELAY:-0}" \
    --env EXAFT_TEST_REFERENCE="${EXAFT_TEST_REFERENCE:-}" --env EXAFT_VERIFY_CONTENT="${EXAFT_VERIFY_CONTENT:-inventory}" \
    --env NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}" "${network[@]}" \
    "$image" bash "/opt/validation/experiments/dynamic_checkpoint/$entry" "$world_per_node" "$steps" "$batch" "$@"
