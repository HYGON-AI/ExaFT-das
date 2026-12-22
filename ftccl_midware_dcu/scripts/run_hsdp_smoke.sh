#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
set -euo pipefail

bypass=0
failed_ranks=""
failure_events=1
replica_size=0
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
  --bypass              Bypass the selected ranks after the first collective.
  --failed-ranks CSV    Physical failed ranks. Required with --bypass.
                        For continuous tests, use semicolon groups, e.g. 2,3;4,5.
  --failure-events N    Number of sequential failure groups. Default: 1.
  --replica-size N      Expected physical ranks per group. Default: first group size.
  --build-dir PATH      Build directory. Default: <midware>/build.
  --sync-dir PATH       Shared sync directory. Default: <midware>/runs/hsdp-smoke/sync.
  --count N             Element count for allreduce. Default: 1024.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --hostfile) hostfile="${2:?}"; shift 2 ;;
    --bypass) bypass=1; shift ;;
    --failed-ranks) failed_ranks="${2:?}"; shift 2 ;;
    --failure-events) failure_events="${2:?}"; shift 2 ;;
    --replica-size) replica_size="${2:?}"; shift 2 ;;
    --build-dir) build_dir="${2:?}"; shift 2 ;;
    --sync-dir) sync_dir="${2:?}"; shift 2 ;;
    --count) count="${2:?}"; shift 2 ;;
    --np|--survivors|--map-by)
      echo "$1 is intentionally unsupported; scale comes from --hostfile and survivors are derived" >&2
      usage
      exit 1
      ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown arg: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ -z "${hostfile}" || ! -f "${hostfile}" ]]; then
  echo "missing or invalid --hostfile: ${hostfile}" >&2
  usage
  exit 1
fi
if [[ "${bypass}" == "1" && -z "${failed_ranks}" ]]; then
  echo "--failed-ranks is required with --bypass" >&2
  exit 1
fi

build_dir="${build_dir:-${midware_dir}/build}"
sync_dir="${sync_dir:-${midware_dir}/runs/hsdp-smoke/sync}"
bin="${build_dir}/ftccl_hsdp_allreduce_smoke"
if [[ ! -x "${bin}" || ! -f "${build_dir}/libftccl_midware.so" ]]; then
  echo "missing HSDP smoke or middleware in ${build_dir}" >&2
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
    echo "heterogeneous slots are not supported: first=${slots_per_node}, line=${raw_line}" >&2
    exit 1
  fi
  host_count=$((host_count + 1))
  total_np=$((total_np + slots))
done < "${hostfile}"
if [[ "${total_np}" -le 0 ]]; then
  echo "hostfile has no active ranks: ${hostfile}" >&2
  exit 1
fi

if [[ ! "${failure_events}" =~ ^[0-9]+$ || "${failure_events}" -le 0 ]]; then
  echo "--failure-events must be positive" >&2
  exit 1
fi
if [[ ! "${replica_size}" =~ ^[0-9]+$ ]]; then
  echo "--replica-size must be a non-negative integer" >&2
  exit 1
fi

IFS=';' read -r -a event_groups <<< "${failed_ranks}"
if [[ "${bypass}" == "1" && "${#event_groups[@]}" -ne "${failure_events}" ]]; then
  if [[ "${failure_events}" == "1" ]]; then
    :
  else
    echo "--failed-ranks must contain ${failure_events} semicolon-separated groups" >&2
    exit 1
  fi
fi

active_csv=""
for ((rank = 0; rank < total_np; ++rank)); do
  active_csv+="${active_csv:+,}${rank}"
done
current_world=${total_np}
expected_passes=${total_np}
normalized_failed=""
middleware_bypass=0
if [[ "${bypass}" == "1" && "${failure_events}" -eq 1 ]]; then
  middleware_bypass=1
fi
rm -rf "${sync_dir}"
mkdir -p "${sync_dir}"

for ((event = 1; event <= failure_events; ++event)); do
  group_raw="${event_groups[$((event - 1))]:-${failed_ranks}}"
  declare -A failed_set=()
  failed_count=0
  normalized_group=""
  IFS=',' read -r -a requested_failed <<< "${group_raw}"
  for raw_rank in "${requested_failed[@]}"; do
    rank="${raw_rank//[[:space:]]/}"
    if [[ ! "${rank}" =~ ^[0-9]+$ || "${rank}" -ge "${total_np}" ]]; then
      echo "invalid failed rank '${raw_rank}' for original world size ${total_np}" >&2
      exit 1
    fi
    if [[ "${rank}" == "0" ]]; then
      echo "failed ranks must not contain rank 0" >&2
      exit 1
    fi
    if [[ -n "${failed_set[${rank}]:-}" ]]; then
      echo "duplicate failed rank in event ${event}: ${rank}" >&2
      exit 1
    fi
    case ",${active_csv}," in
      *,${rank},*) ;;
      *) echo "failed rank ${rank} is not active before event ${event}; active=${active_csv}" >&2; exit 1 ;;
    esac
    failed_set[${rank}]=1
    failed_count=$((failed_count + 1))
    normalized_group+="${normalized_group:+,}${rank}"
  done
  if [[ "${failed_count}" -le 0 || "${failed_count}" -ge "${current_world}" ]]; then
    echo "event ${event} failed rank count must be between 1 and $((current_world - 1))" >&2
    exit 1
  fi
  if [[ "${replica_size}" -eq 0 ]]; then
    replica_size=${failed_count}
  elif [[ "${failed_count}" -ne "${replica_size}" ]]; then
    echo "event ${event} has ${failed_count} failed ranks, expected replica-size ${replica_size}" >&2
    exit 1
  fi
  survivors=""
  next_active=""
  IFS=',' read -r -a active_array <<< "${active_csv}"
  for rank in "${active_array[@]}"; do
    if [[ -z "${failed_set[${rank}]:-}" ]]; then
      survivors+="${survivors:+,}${rank}"
      next_active+="${next_active:+,}${rank}"
    fi
  done
  if [[ -z "${survivors}" ]]; then
    echo "event ${event} leaves no survivors" >&2
    exit 1
  fi
  echo "FTCCL_HSDP_REPLICA_PLAN generation=${event} replica_size=${replica_size} parent_world=${current_world} active_ranks=[${active_csv}] failed_ranks=[${normalized_group}] survivors=[${survivors}]"
  if [[ "${bypass}" == "1" ]]; then
    if [[ "${middleware_bypass}" == "1" ]]; then
      "${midware_dir}/scripts/ftccl_bypassctl.py" \
        --sync-dir "${sync_dir}" request \
        --failed-ranks "${normalized_group}" \
        --survivors "${survivors}" \
        --world-size "${total_np}" \
        --generation "${event}" \
        --source manual \
        --reason hsdp-physical-smoke
      mv "${sync_dir}/trigger" "${sync_dir}/trigger.pending"
    fi
    printf '%s\n' "${normalized_group}" > "${sync_dir}/failed_ranks.${event}"
  fi
  active_csv="${next_active}"
  current_world=$((current_world - failed_count))
  expected_passes=${current_world}
done

normalized_failed="${failed_ranks//;/|}"
smoke_log="${sync_dir}/smoke.log"
echo "FTCCL_HSDP_SMOKE hosts=${host_count} slots_per_node=${slots_per_node} np=${total_np} bypass=${bypass} events=${failure_events} replica_size=${replica_size} failed=${normalized_failed:-none}"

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
    export FTCCL_BYPASS_ENABLE="'"${middleware_bypass}"'"
    export FTCCL_HSDP_SMOKE_MIDDLEWARE_BYPASS="'"${middleware_bypass}"'"
    export FTCCL_BYPASS_TRIGGER_AT_START=0
    export FTCCL_BYPASS_DIR="'"${sync_dir}"'"
    export FTCCL_BYPASS_WORLD_SIZE="'"${total_np}"'"
    export FTCCL_BYPASS_FAILED_RANKS="'"${event_groups[0]}"'"
    export FTCCL_BYPASS_VICTIM_MODE=noop
    export FTCCL_HSDP_CONTINUOUS_EVENTS="'"${failure_events}"'"
    rank=${OMPI_COMM_WORLD_RANK}
    exec "'"${bin}"'" "${rank}" "'"${total_np}"'" "'"${count}"'" "'"${failure_events}"'" "'"${replica_size}"'"
  ' 2>&1 | tee "${smoke_log}"
mpirun_status=${PIPESTATUS[0]}
set -e

actual_passes=$(grep -cE "^HSDP_SMOKE_PASS rank=[0-9]+ iter=${failure_events} generation=${failure_events} " "${smoke_log}" || true)
if [[ "${mpirun_status}" -ne 0 || "${actual_passes}" -ne "${expected_passes}" ]]; then
  echo "FTCCL_HSDP_SMOKE_FAILED mpirun_status=${mpirun_status} expected_passes=${expected_passes} actual_passes=${actual_passes}" >&2
  exit 1
fi
echo "FTCCL_HSDP_CONTINUOUS_PASS events=${failure_events} replica_size=${replica_size} expected_passes=${expected_passes} actual_passes=${actual_passes}"
echo "FTCCL_HSDP_SMOKE_SUITE_PASS expected_passes=${expected_passes} actual_passes=${actual_passes}"
