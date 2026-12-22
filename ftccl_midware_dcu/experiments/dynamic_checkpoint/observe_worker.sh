#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
set -euo pipefail
exec python3 -u /opt/validation/tests/dynamic_checkpoint_observer.py "$@"
