#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences

datatest_repo_root() {
  local script_dir="$1"
  cd "${script_dir}/.." && pwd
}

datatest_now() {
  "${FTCCL_TEST_PYTHON:-python3}" - <<'PY'
import time
print(f"{time.time():.9f}")
PY
}

datatest_write_context() {
  local run_dir="$1"
  local command_text="$2"

  {
    echo "date=$(date -Is)"
    echo "hostname=$(hostname)"
    echo "pwd=$(pwd)"
    echo "command=${command_text}"
    echo "SLURM_JOB_ID=${SLURM_JOB_ID:-}"
    echo "SLURM_JOB_NODELIST=${SLURM_JOB_NODELIST:-}"
    env | sort | grep -E '^(FTCCL|FTCCl|SLURM|NCCL|RCCL|HSA|HIP|MASTER|MEGATRON|PYTHON|LD_LIBRARY_PATH|PATH)=' || true
  } > "${run_dir}/context.env"
}

datatest_run_and_summarize() {
  local test_name="$1"
  shift
  local mode_suffix="$1"
  shift

  local script_dir
  script_dir="$(cd "$(dirname "${BASH_SOURCE[1]}")" && pwd)"
  local repo_root="${FTCCL_ROOT:-$(datatest_repo_root "${script_dir}")}"
  local result_root="${FTCCL_DATATEST_RESULT_DIR:-${repo_root}/datatest/result}"
  local timestamp
  timestamp="$(date +%Y%m%d_%H%M%S)"
  local run_dir="${result_root}/${timestamp}_${mode_suffix}"
  local stage_log="${run_dir}/stage.log"

  mkdir -p "${run_dir}"
  source "${repo_root}/env.sh"

  export FTCCL_RUN_ROOT="${run_dir}"

  local cmd=("$@")
  local command_text
  command_text="$(printf '%q ' "${cmd[@]}")"
  datatest_write_context "${run_dir}" "${command_text}"

  local start_time end_time rc
  start_time="$(datatest_now)"
  set +e
  "${cmd[@]}" > "${stage_log}" 2>&1
  rc=$?
  set -e
  end_time="$(datatest_now)"

  "${FTCCL_TEST_PYTHON:-python3}" "${script_dir}/summarize_datatest.py" \
    --test-name "${test_name}" \
    --run-dir "${run_dir}" \
    --stage-log "${stage_log}" \
    --exit-code "${rc}" \
    --start-time "${start_time}" \
    --end-time "${end_time}" \
    --repo-root "${repo_root}" \
    --command "${command_text}"

  exit "${rc}"
}
