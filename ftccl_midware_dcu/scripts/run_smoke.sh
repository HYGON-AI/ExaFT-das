#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
set -euo pipefail

bypass=0
detect=0
dead_rank=""
hostfile=""
build_dir=""
sync_dir=""
count=1024

midware_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
repo_root="$(cd "${midware_dir}/.." && pwd)"
ftccl_home="${FTCCL_HOME:-${FTCCL_RCCL_HOME:-${repo_root}/custom-rccl-dtk-26.04/build}}"
env_file="${repo_root}/env.sh"

usage() {
  cat >&2 <<EOF
usage: $0 --hostfile PATH [OPTIONS]

Required:
  --hostfile PATH       OpenMPI hostfile. Every active line must contain slots=N.

Options:
  --bypass              Publish a bypass request before launching smoke.
  --detect              Enable middleware detector path.
  --dead-rank R         Failed parent rank for bypass. Default: last rank.
  --build-dir PATH      Build directory. Default: <midware>/build.
  --sync-dir PATH       Shared sync directory. Default: <midware>/runs/smoke/sync.
  --count N             Element count for allreduce. Default: 1024.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --hostfile) hostfile="${2:?}"; shift 2 ;;
    --bypass) bypass=1; shift ;;
    --detect) detect=1; shift ;;
    --dead-rank) dead_rank="${2:?}"; shift 2 ;;
    --build-dir) build_dir="${2:?}"; shift 2 ;;
    --sync-dir) sync_dir="${2:?}"; shift 2 ;;
    --count) count="${2:?}"; shift 2 ;;
    --np|--map-by)
      echo "$1 is intentionally unsupported; scale and placement come from --hostfile slots=N" >&2
      usage
      exit 1
      ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown arg: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ -z "${hostfile}" ]]; then
  echo "missing required --hostfile" >&2
  usage
  exit 1
fi
if [[ ! -f "${hostfile}" ]]; then
  echo "hostfile not found: ${hostfile}" >&2
  exit 1
fi

build_dir="${build_dir:-${midware_dir}/build}"
sync_dir="${sync_dir:-${midware_dir}/runs/smoke/sync}"

if [[ ! -x "${build_dir}/ftccl_allreduce_smoke" ]]; then
  echo "missing executable: ${build_dir}/ftccl_allreduce_smoke" >&2
  echo "build ftccl_midware_dcu first" >&2
  exit 1
fi
if [[ ! -f "${build_dir}/libftccl_midware.so" ]]; then
  echo "missing middleware library: ${build_dir}/libftccl_midware.so" >&2
  echo "build ftccl_midware_dcu first" >&2
  exit 1
fi

host_count=0
total_np=0
slots_per_node=""
while IFS= read -r raw_line || [[ -n "${raw_line}" ]]; do
  line="${raw_line%%#*}"
  line="${line#"${line%%[![:space:]]*}"}"
  line="${line%"${line##*[![:space:]]}"}"
  [[ -z "${line}" ]] && continue

  slots=""
  for token in ${line}; do
    case "${token}" in
      slots=*) slots="${token#slots=}" ;;
    esac
  done
  if [[ -z "${slots}" || ! "${slots}" =~ ^[0-9]+$ || "${slots}" -le 0 ]]; then
    echo "invalid hostfile line, expected 'host slots=N': ${raw_line}" >&2
    exit 1
  fi
  if [[ -z "${slots_per_node}" ]]; then
    slots_per_node="${slots}"
  elif [[ "${slots}" != "${slots_per_node}" ]]; then
    echo "heterogeneous slots are not supported by this smoke script: first=${slots_per_node}, line=${raw_line}" >&2
    exit 1
  fi
  host_count=$((host_count + 1))
  total_np=$((total_np + slots))
done < "${hostfile}"

if [[ "${host_count}" -le 0 || "${total_np}" -le 0 ]]; then
  echo "hostfile has no active 'host slots=N' entries: ${hostfile}" >&2
  exit 1
fi

dead_rank="${dead_rank:-$((total_np - 1))}"
if [[ ! "${dead_rank}" =~ ^[0-9]+$ || "${dead_rank}" -ge "${total_np}" ]]; then
  echo "invalid --dead-rank ${dead_rank}; total ranks from hostfile is ${total_np}" >&2
  exit 1
fi

rm -rf "${sync_dir}"
mkdir -p "${sync_dir}"

if [[ "${bypass}" == "1" ]]; then
  "${midware_dir}/scripts/ftccl_bypassctl.py" \
    --sync-dir "${sync_dir}" request \
    --rank "${dead_rank}" \
    --world-size "${total_np}" \
    --generation 1 \
    --source manual \
    --reason smoke-test
fi

export FTCCL_DETECT_RUN_ID="smoke-$(date +%s)-$$"
id_file="${sync_dir}/nccl_unique_id.bin"
smoke_log="${sync_dir}/smoke.log"

echo "FTCCL_MIDWARE_DCU_SMOKE hostfile=${hostfile} hosts=${host_count} slots_per_node=${slots_per_node} np=${total_np} map_by=ppr:${slots_per_node}:node bypass=${bypass} dead_rank=${dead_rank}"
echo "FTCCL_MIDWARE_DCU_HOSTFILE_BEGIN"
cat "${hostfile}"
echo "FTCCL_MIDWARE_DCU_HOSTFILE_END"
which mpirun
mpirun --version | head -5

set +e
mpirun \
  --hostfile "${hostfile}" \
  --map-by "ppr:${slots_per_node}:node" \
  --bind-to none \
  --nooversubscribe \
  --mca orte_abort_on_non_zero_status 0 \
  --mca mpi_abort_on_nonzero_status 0 \
  -np "${total_np}" \
  bash -lc '
    source "'"${env_file}"'"

    export LD_LIBRARY_PATH="'"${ftccl_home}"':'"${ftccl_home}"'/lib:'"${ftccl_home}"'/lib64:${LD_LIBRARY_PATH:-}"
    export LD_PRELOAD="'"${build_dir}"'/libftccl_midware.so"
    export NCCL_ALGO=Ring
    export NCCL_PROTO=SIMPLE
    export NCCL_CCLD_ENABLE="'"${NCCL_CCLD_ENABLE:-1}"'"
    export NCCL_COLLNET_ENABLE=0
    export NCCL_DEBUG="'"${NCCL_DEBUG:-WARN}"'"
    export NCCL_NET_PLUGIN="'"${NCCL_NET_PLUGIN:-shca}"'"
    export RCCL_SDMA_COPY_ENABLE="'"${RCCL_SDMA_COPY_ENABLE:-0}"'"
    export FTCCL_BYPASS_ENABLE=1
    export FTCCL_BYPASS_DIR="'"${sync_dir}"'"
    export FTCCL_BYPASS_WORLD_SIZE="'"${total_np}"'"
    export FTCCL_BYPASS_DEAD_RANK="'"${dead_rank}"'"
    export FTCCL_BYPASS_VICTIM_MODE=exit0
    export FTCCL_SMOKE_EXPECT_BYPASS="'"${bypass}"'"
    export FTCCL_LOG_LEVEL="'"${FTCCL_LOG_LEVEL:-1}"'"
    export FTCCL_DETECT_ENABLE="'"${detect}"'"
    export FTCCL_DETECT_CCLD_ENABLE="'"${FTCCL_DETECT_CCLD_ENABLE:-1}"'"
    export FTCCL_DETECT_TIMEOUT_MS="'"${FTCCL_DETECT_TIMEOUT_MS:-5000}"'"
    export FTCCL_DETECT_RUN_ID="'"${FTCCL_DETECT_RUN_ID}"'"

    rank=${OMPI_COMM_WORLD_RANK}
    exec "'"${build_dir}"'/ftccl_allreduce_smoke" "${rank}" "'"${total_np}"'" "'"${id_file}"'" "'"${count}"'"
  ' 2>&1 | tee "${smoke_log}"
mpirun_status=${PIPESTATUS[0]}
set -e

expected_passes="${total_np}"
if [[ "${bypass}" == "1" ]]; then
  expected_passes=$((total_np - 1))
fi
actual_passes=$(grep -cE '^SMOKE_PASS rank=[0-9]+ iter=2 ' "${smoke_log}" || true)
if [[ "${mpirun_status}" -ne 0 || "${actual_passes}" -ne "${expected_passes}" ]]; then
  echo "FTCCL_MIDDLEWARE_DCU_SMOKE_FAILED mpirun_status=${mpirun_status} expected_passes=${expected_passes} actual_passes=${actual_passes}" >&2
  exit 1
fi
echo "FTCCL_MIDDLEWARE_DCU_SMOKE_PASS expected_passes=${expected_passes} actual_passes=${actual_passes}"
