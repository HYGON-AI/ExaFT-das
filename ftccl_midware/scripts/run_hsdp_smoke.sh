#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
set -euo pipefail

np=8
bypass=0
failed_ranks="4,5"
survivors="0,1,2,3,6,7"
count=1024
midware_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
repo_root="$(cd "${midware_dir}/.." && pwd)"
ftccl_home="${FTCCL_HOME:-${repo_root}/ftccl_lib/build}"
build_dir="${midware_dir}/build"
sync_dir="${FTCCL_BYPASS_DIR:-/tmp/ftccl_hsdp_bypass}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --np) np="${2:?}"; shift 2 ;;
    --bypass) bypass=1; shift ;;
    --failed-ranks) failed_ranks="${2:?}"; shift 2 ;;
    --survivors) survivors="${2:?}"; shift 2 ;;
    --count) count="${2:?}"; shift 2 ;;
    --build-dir) build_dir="${2:?}"; shift 2 ;;
    --sync-dir) sync_dir="${2:?}"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 1 ;;
  esac
done

export FTCCL_BYPASS_DIR="$sync_dir"
source "${midware_dir}/scripts/megatron_env.sh"

bin="${build_dir}/ftccl_hsdp_allreduce_smoke"
if [[ ! -x "$bin" ]]; then
  echo "missing $bin; run: cmake -S ${midware_dir} -B ${build_dir} && cmake --build ${build_dir} -j" >&2
  exit 1
fi

rm -rf "$sync_dir"
mkdir -p "$sync_dir"

if [[ "$bypass" == "1" ]]; then
  FTCCL_PATCH_ENABLE=0 PYTHONPATH= python3 "${midware_dir}/scripts/ftccl_bypassctl.py" \
    --sync-dir "$sync_dir" request \
    --failed-ranks "$failed_ranks" \
    --survivors "$survivors" \
    --world-size "$np" \
    --generation 1 \
    --source manual \
    --reason hsdp-smoke \
    --mark-killed
  export FTCCL_BYPASS_FAILED_RANKS="$failed_ranks"
  export FTCCL_BYPASS_DEAD_RANK="${failed_ranks%%,*}"
else
  unset FTCCL_BYPASS_FAILED_RANKS
  unset FTCCL_BYPASS_DEAD_RANK
fi

export LD_LIBRARY_PATH="${ftccl_home}/lib:${ftccl_home}/lib64:${LD_LIBRARY_PATH:-}"
export LD_PRELOAD="${build_dir}/libftccl_midware.so"
export NCCL_ALGO=RING
export NCCL_PROTO=SIMPLE
export NCCL_CCLD_ENABLE="${NCCL_CCLD_ENABLE:-1}"
export NCCL_COLLNET_ENABLE=0
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export FTCCL_BYPASS_ENABLE=1
export FTCCL_BYPASS_WORLD_SIZE="$np"
export FTCCL_BYPASS_VICTIM_MODE=exit0
export FTCCL_LOG_LEVEL="${FTCCL_LOG_LEVEL:-1}"

id_file="$sync_dir/nccl_unique_id.bin"
mpirun --allow-run-as-root \
  --mca orte_abort_on_non_zero_status 0 \
  --mca mpi_abort_on_nonzero_status 0 \
  -np "$np" bash -lc \
  'rank=${OMPI_COMM_WORLD_RANK}; exec "$0" "$rank" "$1" "$2" "$3"' \
  "$bin" "$np" "$id_file" "$count"
