#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="${FTCCL_ROOT:-$(cd "${script_dir}/../.." && pwd)}"

mode="${FTCCL_E2E_MODE:-no-kill}"
topology="${FTCCL_E2E_TOPOLOGY:-1111}"
inner="${FTCCL_HSDP_INNER:-2}"
strategy="${FTCCL_HSDP_RECOVERY_STRATEGY:-bypass}"
extra_args=()

usage() {
  echo "Usage: $0 [--mode no-kill|real-kill|real-kill-3fail] [--topology 1111] [--inner N] [--recovery-strategy bypass|rebuild-comm|checkpoint] [-- extra launcher args]"
}

while (($#)); do
  case "$1" in
    --mode) mode="$2"; shift 2 ;;
    --mode=*) mode="${1#*=}"; shift ;;
    --topology) topology="$2"; shift 2 ;;
    --topology=*) topology="${1#*=}"; shift ;;
    --inner) inner="$2"; shift 2 ;;
    --inner=*) inner="${1#*=}"; shift ;;
    --recovery-strategy) strategy="$2"; shift 2 ;;
    --recovery-strategy=*) strategy="${1#*=}"; shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; extra_args+=("$@"); break ;;
    *) extra_args+=("$1"); shift ;;
  esac
done

if [[ "${topology}" != "1111" ]]; then
  echo "run_megatron_hsdp_e2e.sh currently supports only --topology 1111" >&2
  exit 2
fi
case "${strategy}" in
  bypass|rebuild-comm|checkpoint) ;;
  *) echo "invalid --recovery-strategy ${strategy}" >&2; exit 2 ;;
esac
if ! [[ "${inner}" =~ ^[0-9]+$ ]] || (( inner <= 0 )); then
  echo "--inner must be a positive integer" >&2
  exit 2
fi
if [[ -z "${FTCCL_HOSTFILE:-}" && ( -z "${SLURM_JOB_ID:-}" || -z "${SLURM_JOB_NODELIST:-}" ) ]]; then
  echo "use an active Slurm allocation or an explicitly allocated FTCCL_HOSTFILE" >&2
  exit 2
fi

source "${repo_root}/env.sh"

if [[ -n "${FTCCL_HOSTFILE:-}" ]]; then
  world_size=$(python3 - "${FTCCL_HOSTFILE}" "${script_dir}" <<'PY'
import sys
sys.path.insert(0, sys.argv[2])
from run_megatron_hsdp_real_kill_demo import parse_hostfile, hostfile_world_size
print(hostfile_world_size(parse_hostfile(sys.argv[1])))
PY
)
else
  slots_per_node="${FTCCL_SLOTS_PER_NODE:-8}"
  host_count=$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | sed '/^$/d' | wc -l | tr -d ' ')
  world_size=$((host_count * slots_per_node))
fi
if (( world_size % inner != 0 )); then
  echo "world_size=${world_size} is not divisible by inner=${inner}" >&2
  exit 2
fi
instances=$((world_size / inner))

export FTCCL_WORLD_SIZE="${world_size}"
export FTCCL_HSDP_INNER="${inner}"
export FTCCL_HSDP_INSTANCES="${instances}"
export FTCCL_HSDP_RECOVERY_STRATEGY="${strategy}"
export FTCCL_TP=1
export FTCCL_PP=1
export FTCCL_CP=1
export FTCCL_EP=1

runner="${script_dir}/run_megatron_hsdp_multinode.sh"
case "${mode}" in
  no-kill)
    export FTCCL_NO_KILL_ITERS="${FTCCL_NO_KILL_ITERS:-4}"
    echo "FTCCL_HSDP_E2E mode=${mode} topology=1111 world=${world_size} inner=${inner} instances=${instances} strategy=${strategy}"
    exec "${runner}" --no-kill --recovery-strategy "${strategy}" "${extra_args[@]}"
    ;;
  real-kill)
    export FTCCL_REAL_KILL_ITERS="${FTCCL_REAL_KILL_ITERS:-200}"
    echo "FTCCL_HSDP_E2E mode=${mode} topology=1111 world=${world_size} inner=${inner} instances=${instances} strategy=${strategy}"
    exec "${runner}" --failure-events 1 --failure-replica random --failure-delays 0 --recovery-strategy "${strategy}" "${extra_args[@]}"
    ;;
  real-kill-3fail)
    export FTCCL_REAL_KILL_ITERS="${FTCCL_REAL_KILL_ITERS:-24}"
    echo "FTCCL_HSDP_E2E mode=${mode} topology=1111 world=${world_size} inner=${inner} instances=${instances} strategy=${strategy}"
    exec "${runner}" --failure-events 3 --failure-replica random --recovery-strategy "${strategy}" "${extra_args[@]}"
    ;;
  *) echo "invalid --mode ${mode}" >&2; exit 2 ;;
esac
