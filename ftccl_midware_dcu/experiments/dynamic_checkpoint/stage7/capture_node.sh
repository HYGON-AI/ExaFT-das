#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
set -euo pipefail

node=${SLURMD_NODENAME:-$(hostname -s)}
capture="$FTCCL_STAGE7_CAPTURE/$node"
mkdir -p "$capture"

/opt/hyhal/bin/hy-smi -P -u --showmemuse --showmemavailable --json > "$capture/hy-smi.txt" 2>&1 || echo "$?" > "$capture/hy-smi.exit"
LC_ALL=C free -m > "$capture/free.txt" 2>&1 || echo "$?" > "$capture/free.exit"
scontrol show node "$node" > "$capture/scontrol.txt" 2>&1 || echo "$?" > "$capture/scontrol.exit"
date +%s > "$capture/captured_at.txt"
