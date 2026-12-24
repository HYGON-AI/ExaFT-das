#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="${EXAFT_ROOT:-$(cd "${script_dir}/.." && pwd)}"
source "${script_dir}/common.sh"

cmd=("${repo_root}/exaft_midware_dcu/scripts/run_megatron_hsdp_e2e.sh" "--mode" "real-kill" "--recovery-strategy" "bypass")
if (($#)); then
  cmd+=("$@")
fi

datatest_run_and_summarize "bypass_recovery_speed" "bypass_recovery_speed" "${cmd[@]}"
