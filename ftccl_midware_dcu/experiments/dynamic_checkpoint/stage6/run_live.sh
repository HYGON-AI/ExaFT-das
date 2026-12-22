#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
set -euo pipefail

ftccl=$1
bridge=$2
core=$3
cm=$4
run=$5
here=$(cd -- "$(dirname -- "$0")" && pwd)
stage5=${here%/*}
producer="$cm/hcu-training-reliability/cluster_manager/node_management/node_blacklist_manager.py"
test -r "$producer"
mkdir "$run/fixed-stage6" "$run/dynamic-stage6"
cp -- "$producer" "$run/cm-producer.py"
sha256sum "$run/cm-producer.py" > "$run/cm-producer.sha256"

python3 - "$stage5/stage5_control.json" "$run/dynamic-stage6" <<'PY'
import json
from pathlib import Path
import sys

config = json.loads(Path(sys.argv[1]).read_text())
root = Path(sys.argv[2])
config["f_min"] = 3
config["cluster_manager"] = dict(
    history_dir="risk-history", score_scale=100, min_node_hours=1, coverage_confirmed=True,
    shared_rollback_per_hour=0.25, blacklist_path="cluster-data/blacklist.json",
    incident_labels_path="cluster-data/labels.json", naive_timezone="UTC",
    experiment=True, experimental_score_beta=1.3862943611198906,
)
(root / "controller.json").write_text(json.dumps(config, indent=2) + "\n")
(root / "faults.json").write_text(json.dumps([
    dict(generation=0, phase="step", rank=1, step=25, drain_step=2),
]) + "\n")
PY

unset FTCCL_DYNAMIC_CONTROL_CONFIG FTCCL_TEST_FAULT FTCCL_TEST_FAULT_PLAN FTCCL_TEST_REFERENCE FTCCL_TEST_WRITE_DELAY
export FTCCL_TEST_STAGE6=1 FTCCL_TEST_NODES=1
bash "$stage5/run_stage5.sh" "$ftccl" "$bridge" "$core" "$run" fixed-stage6 2 36 4
export FTCCL_TEST_REFERENCE=/bench/fixed-stage6
exec bash "$stage5/run_stage5.sh" "$ftccl" "$bridge" "$core" "$run" dynamic-stage6 2 36 4
