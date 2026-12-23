#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="${FTCCL_ROOT:-$(cd "${script_dir}/.." && pwd)}"
source "${script_dir}/common.sh"

cmd=("${repo_root}/ftccl_midware_hcu/scripts/run_megatron_hsdp_e2e.sh" "--mode" "no-kill")
if (($#)); then
  cmd+=("$@")
fi

datatest_run_and_summarize "communicator_build_time" "communicator_build_time" "${cmd[@]}"
