#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="${EXAFT_ROOT:-$(cd "${script_dir}/../.." && pwd)}"

strategy="${EXAFT_HSDP_RECOVERY_STRATEGY:-bypass}"
launcher_args=("$@")
for ((i=0; i<${#launcher_args[@]}; i++)); do
  case "${launcher_args[i]}" in
    --recovery-strategy) strategy="${launcher_args[i+1]:?missing recovery strategy}" ;;
    --recovery-strategy=*) strategy="${launcher_args[i]#*=}" ;;
  esac
done

if [[ "${strategy}" == "Warm_Standby" ]]; then
  export EXAFT_PATCH_ENABLE=0 EXAFT_BYPASS_ENABLE=0 EXAFT_DETECT_ENABLE=0 EXAFT_HSDP_RECOVERY_WATCHER=0
  unset EXAFT_RECOVERY_MODE
  exec "${PYTHON_EXEC:-python3}" "${script_dir}/run_megatron_bridge_warm_standby.py" "$@"
fi

if [[ "${strategy}" == "Dynamic_Checkpoint" ]]; then
  export EXAFT_PATCH_ENABLE=0 EXAFT_BYPASS_ENABLE=0 EXAFT_DETECT_ENABLE=0 EXAFT_HSDP_RECOVERY_WATCHER=0
  unset EXAFT_RECOVERY_MODE
  if [[ -n "${EXAFT_BRIDGE_MIDWARE_LIBRARY:-}" ]]; then
    if [[ ! -r "${EXAFT_BRIDGE_MIDWARE_LIBRARY}" ]]; then
      echo "unreadable Bridge middleware: ${EXAFT_BRIDGE_MIDWARE_LIBRARY}" >&2
      exit 2
    fi
    export LD_PRELOAD="${EXAFT_BRIDGE_MIDWARE_LIBRARY}${LD_PRELOAD:+:${LD_PRELOAD}}"
  fi
  exec "${PYTHON_EXEC:-python3}" "${script_dir}/run_megatron_bridge_dynamic_checkpoint.py" "$@"
fi

source "${repo_root}/env.sh"

if [[ -z "${EXAFT_HOSTFILE:-}" && ( -z "${SLURM_JOB_ID:-}" || -z "${SLURM_JOB_NODELIST:-}" ) ]]; then
  echo "use an active Slurm allocation or an explicitly allocated EXAFT_HOSTFILE" >&2
  exit 2
fi

midware_dir="${repo_root}/exaft_midware_dcu"
runner="${midware_dir}/scripts/run_megatron_hsdp_real_kill_demo.py"
if [[ "${strategy}" == "migrate" ]]; then
  runner="${midware_dir}/scripts/run_megatron_migration_demo.py"
fi
if [[ ! -f "${runner}" ]]; then
  echo "missing launcher: ${runner}" >&2
  exit 2
fi

run_root="${EXAFT_RUN_ROOT:-${repo_root}/runs/jobs/${SLURM_JOB_ID:-manual}}"
host_dir="${run_root}/hostfiles"
log_root="${run_root}/logs/megatron-hsdp-multinode"
sync_root="${run_root}/sync/megatron-hsdp-multinode"
mkdir -p "${host_dir}" "${log_root}" "${sync_root}"

slots_per_node="${EXAFT_SLOTS_PER_NODE:-8}"
hostfile="${host_dir}/megatron_hsdp_hosts"
if [[ -n "${EXAFT_HOSTFILE:-}" ]]; then
  cp "${EXAFT_HOSTFILE}" "${hostfile}"
else
  : > "${hostfile}"
  while IFS= read -r node; do
    printf '%s slots=%s\n' "${node}" "${slots_per_node}" >> "${hostfile}"
  done < <(scontrol show hostnames "${SLURM_JOB_NODELIST}")
fi

migration_args=()
if [[ "${strategy}" == "migrate" ]]; then
  spare_hostfile="${host_dir}/megatron_migration_spares"
  if [[ -n "${EXAFT_SPARE_HOSTFILE:-}" ]]; then
    cp "${EXAFT_SPARE_HOSTFILE}" "${spare_hostfile}"
  elif [[ -n "${EXAFT_HOSTFILE:-}" ]]; then
    echo "explicit training hostfile requires EXAFT_SPARE_HOSTFILE for migration" >&2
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
    --spare-device "${EXAFT_MIGRATION_SPARE_DEVICE:-0}"
    --snapshot-iteration "${EXAFT_MIGRATION_SNAPSHOT_ITERATION:-3}")
  if [[ -n "${EXAFT_MIGRATION_RUN_DIR:-}" ]]; then
    migration_args+=(--run-dir "${EXAFT_MIGRATION_RUN_DIR}")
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
if [[ -n "${EXAFT_WORLD_SIZE:-}" && "${EXAFT_WORLD_SIZE}" -ne "${world_size}" ]]; then
  echo "EXAFT_WORLD_SIZE=${EXAFT_WORLD_SIZE} does not match hostfile world=${world_size}" >&2
  exit 2
fi

instances="${EXAFT_HSDP_INSTANCES:-}"
if [[ -z "${instances}" ]]; then
  if (( world_size % 2 != 0 )); then
    echo "default inner=2 requires even world size; set EXAFT_HSDP_INSTANCES explicitly" >&2
    exit 2
  fi
  instances=$((world_size / 2))
fi

if [[ " $* " == *" --no-kill "* ]]; then
  train_iters="${EXAFT_NO_KILL_ITERS:-4}"
  run_name="no-kill"
else
  train_iters="${EXAFT_REAL_KILL_ITERS:-8}"
  run_name="real-kill"
fi

master_addr="${EXAFT_MASTER_ADDR:-$(awk 'NF && $1 !~ /^#/ {print $1; exit}' "${hostfile}")}"
master_port="${EXAFT_MASTER_PORT:-30630}"
run_id="$(date +%Y%m%d_%H%M%S)_${run_name}"
sync_dir="${sync_root}/${run_id}"
log_dir="${log_root}/${run_id}"
mkdir -p "${sync_dir}" "${log_dir}"

export EXAFT_FCCL_LIBRARY="${EXAFT_FCCL_LIBRARY:-${EXAFT_RCCL_HOME}/librccl.so}"
export EXAFT_MIDWARE_LIBRARY="${EXAFT_MIDWARE_LIBRARY:-${midware_dir}/build/libexaft_midware.so}"
export MEGATRON_HOME="${MEGATRON_HOME:-${EXAFT_ROOT}/Megatron-LM}"

echo "EXAFT_MEGATRON_HSDP_MULTINODE job=${SLURM_JOB_ID:-manual} nodes=${SLURM_JOB_NODELIST:-hostfile} world=${world_size} instances=${instances} hostfile=${hostfile} run=${run_id}"
cat "${hostfile}"

python3 "${runner}" \
  --hostfile "${hostfile}" \
  --world-size "${world_size}" \
  --num-layers "${EXAFT_NUM_LAYERS:-2}" \
  --hidden-size "${EXAFT_HIDDEN_SIZE:-128}" \
  --ffn-hidden-size "${EXAFT_FFN_HIDDEN_SIZE:-512}" \
  --num-attention-heads "${EXAFT_NUM_ATTENTION_HEADS:-4}" \
  ${EXAFT_NUM_QUERY_GROUPS:+--num-query-groups "${EXAFT_NUM_QUERY_GROUPS}"} \
  ${EXAFT_GROUP_QUERY_ATTENTION:+--group-query-attention} \
  ${EXAFT_NORMALIZATION:+--normalization "${EXAFT_NORMALIZATION}"} \
  ${EXAFT_POSITION_EMBEDDING_TYPE:+--position-embedding-type "${EXAFT_POSITION_EMBEDDING_TYPE}"} \
  --seq-length "${EXAFT_SEQ_LENGTH:-64}" \
  ${EXAFT_ATTENTION_DROPOUT:+--attention-dropout "${EXAFT_ATTENTION_DROPOUT}"} \
  ${EXAFT_HIDDEN_DROPOUT:+--hidden-dropout "${EXAFT_HIDDEN_DROPOUT}"} \
  ${EXAFT_USE_MCORE_MODELS:+--use-mcore-models} \
  ${EXAFT_USE_FLASH_ATTN:+--use-flash-attn} \
  ${EXAFT_DISABLE_BIAS_LINEAR:+--disable-bias-linear} \
  ${EXAFT_SWIGLU:+--swiglu} \
  ${EXAFT_WINDOW_SIZE:+--window-size="${EXAFT_WINDOW_SIZE}"} \
  --vocab-size "${EXAFT_VOCAB_SIZE:-4096}" \
  --transformer-impl "${EXAFT_TRANSFORMER_IMPL:-transformer_engine}" \
  --precision "${EXAFT_PRECISION:-bf16}" \
  --tp "${EXAFT_TP:-1}" \
  --pp "${EXAFT_PP:-1}" \
  --cp "${EXAFT_CP:-1}" \
  ${EXAFT_CP_COMM_TYPE:+--cp-comm-type "${EXAFT_CP_COMM_TYPE}"} \
  --ep "${EXAFT_EP:-1}" \
  --num-distributed-optimizer-instances "${instances}" \
  --train-iters "${train_iters}" \
  ${EXAFT_GLOBAL_BATCH_SIZE:+--global-batch-size "${EXAFT_GLOBAL_BATCH_SIZE}"} \
  --master-addr "${master_addr}" \
  --master-port "${master_port}" \
  --timeout-seconds "${EXAFT_TIMEOUT_SECONDS:-900}" \
  --sync-dir "${sync_dir}" \
  --log-dir "${log_dir}" \
  ${EXAFT_NO_PERSIST_LAYER_NORM:+--no-persist-layer-norm} \
  ${EXAFT_SEQUENCE_PARALLEL:+--sequence-parallel} \
  ${EXAFT_UNTIE_EMBEDDINGS_AND_OUTPUT_WEIGHTS:+--untie-embeddings-and-output-weights} \
  ${EXAFT_USE_TP_PP_DP_MAPPING:+--use-tp-pp-dp-mapping} \
  "${migration_args[@]}" \
  "$@"
