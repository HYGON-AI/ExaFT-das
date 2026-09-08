for para in $*
do
    if [[ $para == --profiling* ]];then
        profiling=${para#*=}
    fi
done

CURRENT_DIR=$( cd "$( dirname "$0" )" && pwd )
MEGATRON_PATH=$(dirname "$(dirname "${CURRENT_DIR}")")
NCCL_ENV=${LLAMA_ENV_SH:-}
ENV_SETUP=:
if [[ -n "${NCCL_ENV}" ]]; then
    source "${NCCL_ENV}" || exit $?
    printf -v ENV_SETUP 'source %q' "${NCCL_ENV}"
fi

hostfile_input=${1}
node_num=${2}
EXTRA_ARGS=("${@:3}")

if [[ -z "${hostfile_input}" || -z "${node_num}" ]]; then
    echo "Usage: bash run_llama405B.sh <hostfile> <node_num> [--profiling=none|torch|hip]"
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
HOST="$(awk 'NF && $1 !~ /^#/ {print $1; exit}' "${HOSTFILE}")"
PORT="25900"

DATA_PATH="${LLAMA_DATA_PATH:-MOCK}"
TOKENIZER_MODEL_PATH="${LLAMA_TOKENIZER_PATH:-MOCK}"
LOG_DIR="${LLAMA_LOG_DIR:-${CURRENT_DIR}/logs}"
mkdir -p "${LOG_DIR}"
RUN_LOG="${LOG_DIR}/log-$((${GPUS} / 8))nodes-$(date +%F-%H%M%S).log"
CHECKPOINT_PATH="./ckpt_llama405B"
LAUNCH_WITH_BINDING=${LLAMA_LAUNCH_WITH_BINDING:-${CURRENT_DIR}/launch_with_binding.sh}

# Runs Llama 405B model
export TORCHDYNAMO_DISABLE=1
which python
echo "LLAMA405B_RUN hostfile=${HOSTFILE} hosts=${HOSTS} slots_per_node=${SLOTS_PER_NODE} np=${GPUS} map_by=ppr:${SLOTS_PER_NODE}:node precision=bf16 data=${DATA_PATH} tokenizer=${TOKENIZER_MODEL_PATH} log=${RUN_LOG}"
mpirun -np ${GPUS}  --hostfile ${HOSTFILE} \
                    --allow-run-as-root \
                    --map-by ppr:${SLOTS_PER_NODE}:node \
                    --bind-to none \
                    --nooversubscribe \
                    --mca plm_rsh_no_tree_spawn 1 \
                    bash -c "
                    ${ENV_SETUP} && \
                    export TORCHDYNAMO_DISABLE=1 && \
                    \"${CURRENT_DIR}/train_llama405B.sh\" \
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
