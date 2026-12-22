#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
set -euo pipefail

np="${FTCCL_HSDP_INFLIGHT_NP:-8}"
failed_ranks="${FTCCL_HSDP_INFLIGHT_FAILED_RANKS:-4,5}"
count="${FTCCL_HSDP_INFLIGHT_COUNT:-16777216}"
midware_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
repo_root="$(cd "${midware_dir}/.." && pwd)"
ftccl_home="${FTCCL_HOME:-${repo_root}/ftccl_lib/build}"
sync_dir="${FTCCL_BYPASS_DIR:-/tmp/ftccl_hsdp_inflight}"
bin="${midware_dir}/build/ftccl_hsdp_allreduce_smoke"

IFS=',' read -r -a failed <<<"${failed_ranks}"
declare -A failed_set=()
for rank in "${failed[@]}"; do failed_set["${rank}"]=1; done
survivors=()
for ((rank=0; rank<np; rank++)); do
  [[ -v "failed_set[${rank}]" ]] || survivors+=("${rank}")
done
survivor_csv="$(IFS=,; echo "${survivors[*]}")"

rm -rf "${sync_dir}"
mkdir -p "${sync_dir}"
printf '%s\n' "${failed_ranks}" >"${sync_dir}/failed_ranks"
printf '%s\n' "${failed[0]}" >"${sync_dir}/failed_rank"
printf '%s\n' "${survivor_csv}" >"${sync_dir}/survivors"
printf '1\n' >"${sync_dir}/generation"

source "${midware_dir}/scripts/megatron_env.sh"
export FTCCL_RECOVERY_MODE=hsdp
export FTCCL_PATCH_ENABLE=0
export FTCCL_DETECT_ENABLE=0
export FTCCL_DETECT_CCLD_ENABLE=0
export FTCCL_BYPASS_ENABLE=1
export FTCCL_BYPASS_WORLD_SIZE="${np}"
export FTCCL_BYPASS_DIR="${sync_dir}"
export FTCCL_HSDP_INFLIGHT_SMOKE=1
export NCCL_ALGO=RING
export NCCL_PROTO=SIMPLE
export LD_LIBRARY_PATH="${ftccl_home}/lib:${ftccl_home}/lib64:${LD_LIBRARY_PATH:-}"
export LD_PRELOAD="${midware_dir}/build/libftccl_midware.so"

declare -a pids=()
cleanup() {
  for pid in "${pids[@]:-}"; do kill -KILL "${pid}" 2>/dev/null || true; done
}
trap cleanup EXIT

id_file="${sync_dir}/nccl_unique_id.bin"
for ((rank=0; rank<np; rank++)); do
  "${bin}" "${rank}" "${np}" "${id_file}" "${count}" \
    >"${sync_dir}/rank${rank}.log" 2>&1 &
  pids[rank]=$!
done

deadline=$((SECONDS + 60))
for ((rank=0; rank<np; rank++)); do
  while [[ ! -f "${sync_dir}/submitted.${rank}" ]]; do
    (( SECONDS < deadline )) || { echo "timeout waiting for submitted.${rank}" >&2; exit 1; }
    sleep 0.01
  done
done

for rank in "${failed[@]}"; do kill -KILL "${pids[rank]}"; done
for rank in "${failed[@]}"; do
  set +e
  wait "${pids[rank]}"
  status=$?
  set -e
  [[ "${status}" -eq 137 ]] || { echo "victim ${rank} exit ${status}, expected 137" >&2; exit 1; }
  printf '%s\n' "${rank}" >"${sync_dir}/killed.${rank}"
done
printf '1\n' >"${sync_dir}/trigger"

for rank in "${survivors[@]}"; do
  wait "${pids[rank]}"
done

for rank in "${survivors[@]}"; do
  grep -q 'HSDP_SMOKE_PASS.*iter=2' "${sync_dir}/rank${rank}.log"
done
trap - EXIT
echo "HSDP_INFLIGHT_SMOKE_PASS failed=${failed_ranks} survivors=${survivor_csv} logs=${sync_dir}"
