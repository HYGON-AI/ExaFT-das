#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="${FTCCL_ROOT:-$(cd "${script_dir}/../.." && pwd)}"

strategy="${FTCCL_HSDP_RECOVERY_STRATEGY:-bypass}"
launcher_args=("$@")
for ((i=0; i<${#launcher_args[@]}; i++)); do
  case "${launcher_args[i]}" in
    --recovery-strategy) strategy="${launcher_args[i+1]:?missing recovery strategy}" ;;
    --recovery-strategy=*) strategy="${launcher_args[i]#*=}" ;;
  esac
done

if [[ "${strategy}" == "Warm_Standby" ]]; then
  export FTCCL_PATCH_ENABLE=0 FTCCL_BYPASS_ENABLE=0 FTCCL_DETECT_ENABLE=0 FTCCL_HSDP_RECOVERY_WATCHER=0
  unset FTCCL_RECOVERY_MODE
  exec "${PYTHON_EXEC:-python3}" "${script_dir}/run_megatron_bridge_warm_standby.py" "$@"
fi

if [[ "${strategy}" == "Dynamic_Checkpoint" ]]; then
  export FTCCL_PATCH_ENABLE=0 FTCCL_BYPASS_ENABLE=0 FTCCL_DETECT_ENABLE=0 FTCCL_HSDP_RECOVERY_WATCHER=0
  unset FTCCL_RECOVERY_MODE
  if [[ -n "${FTCCL_BRIDGE_MIDWARE_LIBRARY:-}" ]]; then
    if [[ ! -r "${FTCCL_BRIDGE_MIDWARE_LIBRARY}" ]]; then
      echo "unreadable Bridge middleware: ${FTCCL_BRIDGE_MIDWARE_LIBRARY}" >&2
      exit 2
    fi
    export LD_PRELOAD="${FTCCL_BRIDGE_MIDWARE_LIBRARY}${LD_PRELOAD:+:${LD_PRELOAD}}"
  fi
  exec "${PYTHON_EXEC:-python3}" "${script_dir}/run_megatron_bridge_dynamic_checkpoint.py" "$@"
fi

source "${repo_root}/env.sh"

if [[ -z "${FTCCL_HOSTFILE:-}" && ( -z "${SLURM_JOB_ID:-}" || -z "${SLURM_JOB_NODELIST:-}" ) ]]; then
  echo "use an active Slurm allocation or an explicitly allocated FTCCL_HOSTFILE" >&2
  exit 2
fi

midware_dir="${repo_root}/ftccl_midware_dcu"
runner="${midware_dir}/scripts/run_megatron_hsdp_real_kill_demo.py"
if [[ "${strategy}" == "migrate" ]]; then
  runner="${midware_dir}/scripts/run_megatron_migration_demo.py"
fi
if [[ ! -f "${runner}" ]]; then
  echo "missing launcher: ${runner}" >&2
  exit 2
fi

run_root="${FTCCL_RUN_ROOT:-${repo_root}/runs/jobs/${SLURM_JOB_ID:-manual}}"
host_dir="${run_root}/hostfiles"
log_root="${run_root}/logs/megatron-hsdp-multinode"
sync_root="${run_root}/sync/megatron-hsdp-multinode"
mkdir -p "${host_dir}" "${log_root}" "${sync_root}"

slots_per_node="${FTCCL_SLOTS_PER_NODE:-8}"
hostfile="${host_dir}/megatron_hsdp_hosts"
if [[ -n "${FTCCL_HOSTFILE:-}" ]]; then
  cp "${FTCCL_HOSTFILE}" "${hostfile}"
else
  : > "${hostfile}"
  while IFS= read -r node; do
    printf '%s slots=%s\n' "${node}" "${slots_per_node}" >> "${hostfile}"
  done < <(scontrol show hostnames "${SLURM_JOB_NODELIST}")
fi

migration_args=()
if [[ "${strategy}" == "migrate" ]]; then
  spare_hostfile="${host_dir}/megatron_migration_spares"
  if [[ -n "${FTCCL_SPARE_HOSTFILE:-}" ]]; then
    cp "${FTCCL_SPARE_HOSTFILE}" "${spare_hostfile}"
  elif [[ -n "${FTCCL_HOSTFILE:-}" ]]; then
    echo "explicit training hostfile requires FTCCL_SPARE_HOSTFILE for migration" >&2
    exit 2
  else
    if (( $(wc -l < "${hostfile}") < 2 )); then
      echo "migration needs at least one training node and one spare node" >&2
      exit 2
    fi
    tail -n1 "${hostfile}" > "${spare_hostfile}"
    sed '$d' "${hostfile}" > "${hostfile}.training"
    mv "${hostfile}.training" "${hostfile}"
  fi
  migration_args+=(--recovery-strategy migrate --spare-hostfile "${spare_hostfile}"
    --spare-device "${FTCCL_MIGRATION_SPARE_DEVICE:-0}"
    --snapshot-iteration "${FTCCL_MIGRATION_SNAPSHOT_ITERATION:-3}")
  if [[ -n "${FTCCL_MIGRATION_RUN_DIR:-}" ]]; then
    migration_args+=(--run-dir "${FTCCL_MIGRATION_RUN_DIR}")
  fi
fi

host_count=$(wc -l < "${hostfile}" | tr -d ' ')
world_size=$(python3 - "${hostfile}" "${script_dir}" <<'PY'
import sys
sys.path.insert(0, sys.argv[2])
from run_megatron_hsdp_real_kill_demo import parse_hostfile, hostfile_world_size
print(hostfile_world_size(parse_hostfile(sys.argv[1])))
PY
)
if [[ -n "${FTCCL_WORLD_SIZE:-}" && "${FTCCL_WORLD_SIZE}" -ne "${world_size}" ]]; then
  echo "FTCCL_WORLD_SIZE=${FTCCL_WORLD_SIZE} does not match hostfile world=${world_size}" >&2
  exit 2
fi

instances="${FTCCL_HSDP_INSTANCES:-}"
if [[ -z "${instances}" ]]; then
  if (( world_size % 2 != 0 )); then
    echo "default inner=2 requires even world size; set FTCCL_HSDP_INSTANCES explicitly" >&2
    exit 2
  fi
  instances=$((world_size / 2))
fi

if [[ " $* " == *" --no-kill "* ]]; then
  train_iters="${FTCCL_NO_KILL_ITERS:-4}"
  run_name="no-kill"
else
  train_iters="${FTCCL_REAL_KILL_ITERS:-8}"
  run_name="real-kill"
fi

master_addr="${FTCCL_MASTER_ADDR:-$(awk 'NF && $1 !~ /^#/ {print $1; exit}' "${hostfile}")}"
master_port="${FTCCL_MASTER_PORT:-30630}"
run_id="$(date +%Y%m%d_%H%M%S)_${run_name}"
sync_dir="${sync_root}/${run_id}"
log_dir="${log_root}/${run_id}"
mkdir -p "${sync_dir}" "${log_dir}"

export FTCCL_FCCL_LIBRARY="${FTCCL_FCCL_LIBRARY:-${FTCCL_RCCL_HOME}/librccl.so}"
export FTCCL_MIDWARE_LIBRARY="${FTCCL_MIDWARE_LIBRARY:-${midware_dir}/build/libftccl_midware.so}"
export MEGATRON_HOME="${MEGATRON_HOME:-${FTCCL_ROOT}/Megatron-LM}"

echo "FTCCL_MEGATRON_HSDP_MULTINODE job=${SLURM_JOB_ID:-manual} nodes=${SLURM_JOB_NODELIST:-hostfile} world=${world_size} instances=${instances} hostfile=${hostfile} run=${run_id}"
cat "${hostfile}"

python3 "${runner}" \
  --hostfile "${hostfile}" \
  --world-size "${world_size}" \
  --num-layers "${FTCCL_NUM_LAYERS:-2}" \
  --hidden-size "${FTCCL_HIDDEN_SIZE:-128}" \
  --ffn-hidden-size "${FTCCL_FFN_HIDDEN_SIZE:-512}" \
  --num-attention-heads "${FTCCL_NUM_ATTENTION_HEADS:-4}" \
  ${FTCCL_NUM_QUERY_GROUPS:+--num-query-groups "${FTCCL_NUM_QUERY_GROUPS}"} \
  ${FTCCL_GROUP_QUERY_ATTENTION:+--group-query-attention} \
  ${FTCCL_NORMALIZATION:+--normalization "${FTCCL_NORMALIZATION}"} \
  ${FTCCL_POSITION_EMBEDDING_TYPE:+--position-embedding-type "${FTCCL_POSITION_EMBEDDING_TYPE}"} \
  --seq-length "${FTCCL_SEQ_LENGTH:-64}" \
  ${FTCCL_ATTENTION_DROPOUT:+--attention-dropout "${FTCCL_ATTENTION_DROPOUT}"} \
  ${FTCCL_HIDDEN_DROPOUT:+--hidden-dropout "${FTCCL_HIDDEN_DROPOUT}"} \
  ${FTCCL_USE_MCORE_MODELS:+--use-mcore-models} \
  ${FTCCL_USE_FLASH_ATTN:+--use-flash-attn} \
  ${FTCCL_DISABLE_BIAS_LINEAR:+--disable-bias-linear} \
  ${FTCCL_SWIGLU:+--swiglu} \
  ${FTCCL_WINDOW_SIZE:+--window-size="${FTCCL_WINDOW_SIZE}"} \
  --vocab-size "${FTCCL_VOCAB_SIZE:-4096}" \
  --transformer-impl "${FTCCL_TRANSFORMER_IMPL:-transformer_engine}" \
  --precision "${FTCCL_PRECISION:-bf16}" \
  --tp "${FTCCL_TP:-1}" \
  --pp "${FTCCL_PP:-1}" \
  --cp "${FTCCL_CP:-1}" \
  ${FTCCL_CP_COMM_TYPE:+--cp-comm-type "${FTCCL_CP_COMM_TYPE}"} \
  --ep "${FTCCL_EP:-1}" \
  --num-distributed-optimizer-instances "${instances}" \
  --train-iters "${train_iters}" \
  ${FTCCL_GLOBAL_BATCH_SIZE:+--global-batch-size "${FTCCL_GLOBAL_BATCH_SIZE}"} \
  --master-addr "${master_addr}" \
  --master-port "${master_port}" \
  --timeout-seconds "${FTCCL_TIMEOUT_SECONDS:-900}" \
  --sync-dir "${sync_dir}" \
  --log-dir "${log_dir}" \
  ${FTCCL_NO_PERSIST_LAYER_NORM:+--no-persist-layer-norm} \
  ${FTCCL_SEQUENCE_PARALLEL:+--sequence-parallel} \
  ${FTCCL_UNTIE_EMBEDDINGS_AND_OUTPUT_WEIGHTS:+--untie-embeddings-and-output-weights} \
  ${FTCCL_USE_TP_PP_DP_MAPPING:+--use-tp-pp-dp-mapping} \
  "${migration_args[@]}" \
  "$@"
