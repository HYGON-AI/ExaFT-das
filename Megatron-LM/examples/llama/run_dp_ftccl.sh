#!/bin/bash
set -euo pipefail

CURRENT_DIR=$(cd "$(dirname "$0")" && pwd)
FTCCL_REPO=${FTCCL_ROOT:-$(cd "${CURRENT_DIR}/../../.." && pwd)}
MIDWARE_DIR=${FTCCL_MIDWARE_DIR:-${FTCCL_REPO}/ftccl_midware_dcu}
SUPERVISOR=${MIDWARE_DIR}/scripts/run_megatron_real_kill_demo.py

hostfile_input=${1:-}
node_num=${2:-}
shift 2 || true

if [[ -z "${hostfile_input}" || -z "${node_num}" ]]; then
    echo "Usage: bash run_dp_ftccl.sh <hostfile> <node_num> [--kill-rank=N] [extra train args]" >&2
    exit 1
fi
if [[ ! -f "${hostfile_input}" ]]; then
    echo "Hostfile not found: ${hostfile_input}" >&2
    exit 1
fi
if [[ ! -x "${SUPERVISOR}" ]]; then
    chmod +x "${SUPERVISOR}" 2>/dev/null || true
fi
if [[ ! -f "${SUPERVISOR}" ]]; then
    echo "FTCCL supervisor not found: ${SUPERVISOR}" >&2
    exit 1
fi

for arg in "$@"; do
    case "${arg}" in
        --bypass-source|--bypass-source=*)
            echo "run_dp_ftccl.sh follows the NV real-kill supervisor path and does not accept --bypass-source" >&2
            exit 1
            ;;
    esac
done

python "${SUPERVISOR}" \
    --hostfile "${hostfile_input}" \
    --node-num "${node_num}" \
    "$@"
