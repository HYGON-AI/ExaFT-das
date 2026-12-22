#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="${FTCCL_ROOT:-$(cd "${script_dir}/.." && pwd)}"
source "${script_dir}/common.sh"

cmd=("${repo_root}/ftccl_midware_dcu/scripts/run_megatron_hsdp_e2e.sh" "--mode" "real-kill" "--recovery-strategy" "bypass")
if (($#)); then
  cmd+=("$@")
fi

datatest_run_and_summarize "bypass_recovery_speed" "bypass_recovery_speed" "${cmd[@]}"
