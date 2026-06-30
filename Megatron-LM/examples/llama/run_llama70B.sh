for para in $*
do
    if [[ $para == --profiling* ]];then
        profiling=${para#*=}
    fi
done

CURRENT_DIR=$( cd "$( dirname "$0" )" && pwd )
MEGATRON_PATH=$( dirname $( dirname ${CURRENT_DIR}))

hostfile_input=${1}
node_num=${2}
EXTRA_ARGS=("${@:3}")

if [[ -z "${hostfile_input}" || -z "${node_num}" ]]; then
    echo "Usage: bash run_llama70B.sh <hostfile> <node_num> [--profiling=none|torch|hip]"
    exit 1
fi

if [[ ! -f "${hostfile_input}" ]]; then
    echo "Hostfile not found: ${hostfile_input}"
    exit 1
fi

profiling=${profiling:-none}
EXTRA_ARGS_QUOTED=$(printf ' %q' "${EXTRA_ARGS[@]}")
HOSTFILE="${CURRENT_DIR}/hostfile_slots"
rm -f ${HOSTFILE}
awk -v n="${node_num}" '
    NF && $1 !~ /^#/ {
        line=$0
        if (line !~ /(^|[[:space:]])slots=[0-9]+/) {
            line=line " slots=8"
        }
        print line
        count++
        if (count >= n) {
            exit
        }
    }
' "${hostfile_input}" > "${HOSTFILE}"

HOSTS=$(awk 'NF && $1 !~ /^#/ {count++} END {print count+0}' "${HOSTFILE}")
if [[ "${HOSTS}" -ne "${node_num}" ]]; then
    echo "Hostfile ${hostfile_input} only provides ${HOSTS} usable hosts, expected ${node_num}"
    exit 1
fi

SLOTS_PER_NODE=$(awk '
    NF && $1 !~ /^#/ {
        slot=0
        for (i=1; i<=NF; i++) {
            if ($i ~ /^slots=/) {
                split($i, a, "=")
                slot=a[2]
            }
        }
        if (slot <= 0) {
            slot=8
        }
        if (NR == 1) {
            first=slot
        } else if (slot != first) {
            mismatch=1
        }
    }
    END {
        if (mismatch) {
            exit 2
        }
        print first+0
    }
' "${HOSTFILE}")
if [[ $? -ne 0 || "${SLOTS_PER_NODE}" -le 0 ]]; then
    echo "All hostfile entries must have the same positive slots value for ppr mapping"
    exit 1
fi

GPUS=$(awk '
    NF && $1 !~ /^#/ {
        slot=0
        for (i=1; i<=NF; i++) {
            if ($i ~ /^slots=/) {
                split($i, a, "=")
                slot=a[2]
            }
        }
        if (slot <= 0) {
            slot=8
        }
        total += slot
    }
    END {print total+0}
' "${HOSTFILE}")
HOST_NAME="$(awk 'NF && $1 !~ /^#/ {print $1; exit}' "${HOSTFILE}")"
HOST="${LLAMA_MASTER_ADDR:-${HOST_NAME}}"
MASTER_IFNAME="${LLAMA_MASTER_IFNAME:-${LLAMA_NCCL_SOCKET_IFNAME:-}}"
if [[ -z "${LLAMA_MASTER_ADDR:-}" && -n "${MASTER_IFNAME}" ]]; then
    if [[ "$(hostname)" == "${HOST_NAME}" || "$(hostname -s)" == "${HOST_NAME}" ]]; then
        MASTER_IFADDR=$(ip -o -4 addr show dev "${MASTER_IFNAME}" 2>/dev/null | awk '{split($4,a,"/"); print a[1]; exit}')
    else
        MASTER_IFADDR=$(ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null "${HOST_NAME}" "ip -o -4 addr show dev '${MASTER_IFNAME}' 2>/dev/null | awk '{split(\$4,a,\"/\"); print a[1]; exit}'" 2>/dev/null || true)
    fi
    if [[ -n "${MASTER_IFADDR}" ]]; then
        HOST="${MASTER_IFADDR}"
    else
        echo "WARN: failed to resolve ${HOST_NAME}:${MASTER_IFNAME}; fallback to ${HOST_NAME}" >&2
    fi
fi
PORT="${LLAMA_MASTER_PORT:-25900}"

DATA_PATH="/public/home/scnethpc26107/sdr/requirements/wikitext_llama3_text_document"
TOKENIZER_MODEL_PATH="/public/home/scnethpc26107/sdr/requirements/llama3.1-8B"
LOG_DIR="${LLAMA_LOG_DIR:-${CURRENT_DIR}/logs}"
mkdir -p "${LOG_DIR}"
RUN_LOG="${LOG_DIR}/log-$((${GPUS} / 8))nodes-$(date +%F-%H%M%S).log"
CHECKPOINT_PATH="./ckpt_llama70B"
NCCL_ENV=/public/home/scnethpc26107/sdr/ftccl-lxc/env.sh                           # Please adjust the variables based on the actual NET being used
LAUNCH_WITH_BINDING=${CURRENT_DIR}/launch_with_binding.sh # Please adjust the variables based on the actual NET being used

# Runs Llama 70B model
eval "$($(command -v conda) shell.bash hook)"
source ${NCCL_ENV}
export PATH=/public/home/scnethpc26107/.conda/envs/ftccl/bin:${PATH}
export LD_LIBRARY_PATH=/public/software/compiler/dtk-26.04/dcc/gcvm/lib:${LD_LIBRARY_PATH:-}
export TORCHDYNAMO_DISABLE=1
export MEGATRON_SKIP_UNIFIED_MEMORY_BUILD=${MEGATRON_SKIP_UNIFIED_MEMORY_BUILD:-1}
if [[ -n "${LLAMA_NCCL_SOCKET_IFNAME:-}" ]]; then
    export NCCL_SOCKET_IFNAME=${LLAMA_NCCL_SOCKET_IFNAME}
fi
if [[ -n "${LLAMA_C10D_SOCKET_IFNAME:-}" ]]; then
    export C10D_SOCKET_IFNAME=${LLAMA_C10D_SOCKET_IFNAME}
fi
export MCORE_FORCE_REDUCE_SCATTER_CKPT_PLAN=${MCORE_FORCE_REDUCE_SCATTER_CKPT_PLAN:-0}
export MCORE_CKPT_PLAN_FILE_GATHER=${MCORE_CKPT_PLAN_FILE_GATHER:-0}
which python
echo "LLAMA70B_RUN hostfile=${HOSTFILE} hosts=${HOSTS} slots_per_node=${SLOTS_PER_NODE} np=${GPUS} map_by=ppr:${SLOTS_PER_NODE}:node precision=bf16 data=${DATA_PATH} tokenizer=${TOKENIZER_MODEL_PATH} log=${RUN_LOG}"
mpirun -np ${GPUS}  --hostfile ${HOSTFILE} \
                    --allow-run-as-root \
                    --map-by ppr:${SLOTS_PER_NODE}:node \
                    --bind-to none \
                    --nooversubscribe \
                    --mca plm_rsh_no_tree_spawn 1 \
                    bash -c "
                    eval \"\$($(command -v conda) shell.bash hook)\" && \
                    source ${NCCL_ENV} && \
                    export PATH=/public/home/scnethpc26107/.conda/envs/ftccl/bin:\${PATH} && \
                    export LD_LIBRARY_PATH=/public/software/compiler/dtk-26.04/dcc/gcvm/lib:\${LD_LIBRARY_PATH:-} && \
                    export TORCHDYNAMO_DISABLE=1 && \
                    export MEGATRON_SKIP_UNIFIED_MEMORY_BUILD=${MEGATRON_SKIP_UNIFIED_MEMORY_BUILD:-1} && \
                    export NCCL_SOCKET_IFNAME=${LLAMA_NCCL_SOCKET_IFNAME:-${NCCL_SOCKET_IFNAME:-}} && \
                    export C10D_SOCKET_IFNAME=${LLAMA_C10D_SOCKET_IFNAME:-${C10D_SOCKET_IFNAME:-}} && \
                    export LLAMA_LAUNCH_TRACE=${LLAMA_LAUNCH_TRACE:-0} && \
                    export MCORE_FORCE_REDUCE_SCATTER_CKPT_PLAN=${MCORE_FORCE_REDUCE_SCATTER_CKPT_PLAN:-0} && \
                    export MCORE_CKPT_PLAN_FILE_GATHER=${MCORE_CKPT_PLAN_FILE_GATHER:-0} && \
                    ./train_llama70B.sh \
                    ${HOST} \
                    ${PORT} \
                    --data_path=$DATA_PATH \
                    --tokenizer_path=$TOKENIZER_MODEL_PATH \
                    --checkpoint_path=$CHECKPOINT_PATH \
                    --launch_with_binding=${LAUNCH_WITH_BINDING} \
                    --profiling=$profiling ${EXTRA_ARGS_QUOTED}" > "${RUN_LOG}" 2>&1

status=$?
wait || true
exit ${status}
