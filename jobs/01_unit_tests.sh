#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

ftccl_stage "python-unit-tests"
cd "${FTCCL_MIDWARE_DIR}"

test_python="${FTCCL_TEST_PYTHON:-python}"
if ! "${test_python}" -c 'import pytest' >/dev/null 2>&1; then
  echo "pytest is not installed in ${test_python}" >&2
  exit 2
fi

"${test_python}" -m py_compile \
  python/sitecustomize.py \
  python/ftccl_megatron_patch/__init__.py \
  python/ftccl_megatron_patch/installer.py \
  python/ftccl_megatron_patch/patch_utils.py \
  python/ftccl_megatron_patch/runtime.py \
  python/ftccl_megatron_patch/state.py \
  scripts/ftccl_bypassctl.py \
  scripts/run_megatron_hsdp_real_kill_demo.py

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "${test_python}" -m pytest -q \
  tests/test_hsdp_recovery_state.py \
  tests/test_hsdp_runtime_dispatch.py \
  tests/test_hsdp_real_kill_launcher.py \
  tests/test_dp_real_kill_launcher.py
