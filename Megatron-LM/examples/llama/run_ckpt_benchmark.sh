#!/bin/bash
set -euo pipefail

CURRENT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=${FTCCL_ROOT:-$(cd "${CURRENT_DIR}/../../.." && pwd)}

PARTITION=""
NODES=""
MODEL=8B
PARALLEL_MODE=dp
CKPT_MODE=none
CHECKPOINT_PATH=""
TRAIN_ITERS=""
SAVE_INTERVAL=""
TIME_LIMIT=02:00:00
JOB_NAME=ftccl-ckpt
DRY_RUN=0
SUBMIT=0
EXTRA_ARGS=()

usage() {
    cat <<USAGE
Usage: bash run_ckpt_benchmark.sh --submit|--dry-run --partition NAME --nodes N [options]

Options:
  --partition NAME            Slurm partition on your cluster (required)
  --nodes N                   Number of nodes to request and run
  --model 8B|70B|405B          Llama script family (default: 8B)
  --parallel-mode dp|hsdp      Megatron training parallel mode (default: dp)
  --ckpt-mode none|save|load   Checkpoint action (default: none)
  --checkpoint_path PATH       Checkpoint directory
  --train-iters N              Override train iterations
  --save-interval N            Override save interval
  --time HH:MM:SS              Slurm time limit (default: 02:00:00)
  --job-name NAME              Slurm job name (default: ftccl-ckpt)
  --submit                     Submit sbatch job
  --dry-run                    Print generated sbatch script, do not submit
  --                           Pass remaining args through to run_llama*.sh/train_llama*.sh

Examples:
  bash run_ckpt_benchmark.sh --dry-run --partition YOUR_PARTITION --nodes 8 --model 70B --parallel-mode dp --ckpt-mode save --train-iters 2 --save-interval 2 --checkpoint_path /path/to/ckpt
  bash run_ckpt_benchmark.sh --dry-run --partition YOUR_PARTITION --nodes 8 --model 70B --parallel-mode dp --ckpt-mode load --train-iters 3 --checkpoint_path /path/to/ckpt
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --partition) PARTITION=${2:?}; shift 2 ;;
        --partition=*) PARTITION=${1#*=}; shift ;;
        --nodes) NODES=${2:?}; shift 2 ;;
        --nodes=*) NODES=${1#*=}; shift ;;
        --model) MODEL=${2:?}; shift 2 ;;
        --model=*) MODEL=${1#*=}; shift ;;
        --parallel-mode) PARALLEL_MODE=${2:?}; shift 2 ;;
        --parallel-mode=*) PARALLEL_MODE=${1#*=}; shift ;;
        --ckpt-mode) CKPT_MODE=${2:?}; shift 2 ;;
        --ckpt-mode=*) CKPT_MODE=${1#*=}; shift ;;
        --checkpoint_path|--checkpoint-path) CHECKPOINT_PATH=${2:?}; shift 2 ;;
        --checkpoint_path=*|--checkpoint-path=*) CHECKPOINT_PATH=${1#*=}; shift ;;
        --train-iters) TRAIN_ITERS=${2:?}; shift 2 ;;
        --train-iters=*) TRAIN_ITERS=${1#*=}; shift ;;
        --save-interval) SAVE_INTERVAL=${2:?}; shift 2 ;;
        --save-interval=*) SAVE_INTERVAL=${1#*=}; shift ;;
        --time) TIME_LIMIT=${2:?}; shift 2 ;;
        --time=*) TIME_LIMIT=${1#*=}; shift ;;
        --job-name) JOB_NAME=${2:?}; shift 2 ;;
        --job-name=*) JOB_NAME=${1#*=}; shift ;;
        --submit) SUBMIT=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        --help|-h) usage; exit 0 ;;
        --) shift; EXTRA_ARGS+=("$@"); break ;;
        *) EXTRA_ARGS+=("$1"); shift ;;
    esac
done

if [[ -z "${NODES}" || -z "${PARTITION}" ]]; then
    echo "--nodes and --partition are required" >&2
    usage >&2
    exit 1
fi
if [[ "${SUBMIT}" == "${DRY_RUN}" ]]; then
    echo "Specify exactly one of --submit or --dry-run" >&2
    exit 1
fi
case "${MODEL}" in
    8B) RUN_SCRIPT=run_llama8B.sh ;;
    70B) RUN_SCRIPT=run_llama70B.sh ;;
    405B) RUN_SCRIPT=run_llama405B.sh ;;
    *) echo "Unsupported --model=${MODEL}; expected 8B, 70B, or 405B" >&2; exit 1 ;;
esac
case "${PARALLEL_MODE}" in dp|hsdp) ;; *) echo "Unsupported --parallel-mode=${PARALLEL_MODE}" >&2; exit 1 ;; esac
case "${CKPT_MODE}" in none|save|load) ;; *) echo "Unsupported --ckpt-mode=${CKPT_MODE}" >&2; exit 1 ;; esac
if [[ "${CKPT_MODE}" != "none" && -z "${CHECKPOINT_PATH}" ]]; then
    echo "--checkpoint_path is required for --ckpt-mode=${CKPT_MODE}" >&2
    exit 1
fi
if [[ "${CKPT_MODE}" == "save" && -z "${TRAIN_ITERS}" && -z "${SAVE_INTERVAL}" ]]; then
    echo "warning: save mode without --train-iters/--save-interval may create more checkpoints than intended" >&2
fi
if [[ "${MODEL}" == "405B" && "${NODES}" -lt 32 ]]; then
    echo "warning: 405B usually needs many nodes; requested nodes=${NODES}" >&2
fi
if [[ "${MODEL}" == "70B" && "${NODES}" -lt 8 ]]; then
    echo "warning: 70B usually starts from about 8 nodes; requested nodes=${NODES}" >&2
fi

RUN_ARGS=(
    "--parallel-mode=${PARALLEL_MODE}"
    "--ckpt-mode=${CKPT_MODE}"
)
if [[ -n "${CHECKPOINT_PATH}" ]]; then
    RUN_ARGS+=("--checkpoint_path=${CHECKPOINT_PATH}")
fi
if [[ -n "${TRAIN_ITERS}" ]]; then
    RUN_ARGS+=("--train-iters=${TRAIN_ITERS}")
fi
if [[ -n "${SAVE_INTERVAL}" ]]; then
    RUN_ARGS+=("--save-interval=${SAVE_INTERVAL}")
fi
RUN_ARGS+=("${EXTRA_ARGS[@]}")
RUN_ARGS_QUOTED=$(printf ' %q' "${RUN_ARGS[@]}")

STAMP=$(date +%Y%m%d_%H%M%S)
RUN_ROOT="${REPO_ROOT}/ckpt_runs/${MODEL}/${PARALLEL_MODE}/${CKPT_MODE}/${STAMP}"
SBATCH_FILE="${RUN_ROOT}/job.sbatch"
mkdir -p "${RUN_ROOT}"

cat > "${SBATCH_FILE}" <<SBATCH
#!/bin/bash
#SBATCH -J ${JOB_NAME}
#SBATCH -p ${PARTITION}
#SBATCH -N ${NODES}
#SBATCH --gres=dcu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -t ${TIME_LIMIT}
#SBATCH -o ${RUN_ROOT}/slurm-%j.out
#SBATCH -e ${RUN_ROOT}/slurm-%j.err

set -euo pipefail
cd "${CURRENT_DIR}"
if [[ -n "\${LLAMA_ENV_SH:-}" ]]; then
    source "\${LLAMA_ENV_SH}"
fi
HOSTFILE=${RUN_ROOT}/hostfile
srun hostname | sort -u > "\${HOSTFILE}"
HOST_COUNT=\$(awk 'NF && \$1 !~ /^#/ {count++} END {print count+0}' "\${HOSTFILE}")
if [[ "\${HOST_COUNT}" -ne ${NODES} ]]; then
    echo "Expected ${NODES} hosts, got \${HOST_COUNT}" >&2
    cat "\${HOSTFILE}" >&2
    exit 1
fi

echo "CKPT_BENCHMARK model=${MODEL} parallel=${PARALLEL_MODE} mode=${CKPT_MODE} nodes=${NODES} partition=${PARTITION} run_root=${RUN_ROOT}"
echo "hostfile=\${HOSTFILE}"
cat "\${HOSTFILE}"

bash ${RUN_SCRIPT} "\${HOSTFILE}" ${NODES}${RUN_ARGS_QUOTED} 2>&1 | tee ${RUN_ROOT}/benchmark.log
SBATCH

if [[ "${DRY_RUN}" == "1" ]]; then
    echo "DRY_RUN sbatch_file=${SBATCH_FILE}"
    cat "${SBATCH_FILE}"
    exit 0
fi

JOB_ID=$(sbatch --parsable "${SBATCH_FILE}")
echo "submitted job=${JOB_ID} run_root=${RUN_ROOT} sbatch=${SBATCH_FILE}"
