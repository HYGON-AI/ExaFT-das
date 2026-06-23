#!/usr/bin/env bash
set -euo pipefail

jobs_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

for stage in \
  01_unit_tests.sh \
  02_dp_smoke.sh \
  03_hsdp_smoke.sh \
  04_megatron_no_kill.sh \
  05_megatron_real_kill.sh \
  06_dp_megatron_real_kill.sh; do
  bash "${jobs_dir}/${stage}"
done
