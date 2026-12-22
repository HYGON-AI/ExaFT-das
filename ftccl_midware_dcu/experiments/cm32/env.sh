# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
# Source in the private controller process only. Containers get the Bridge environment.
lab=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$lab:$lab/experiment:$lab/stack/cm:$lab/stack/ftccl/scripts:$lab/stack/ftccl/python:$lab/stack/lib"
export FTCCL_PATCH_ENABLE=0 FTCCL_BYPASS_ENABLE=0 FTCCL_DETECT_ENABLE=0 FTCCL_HSDP_RECOVERY_WATCHER=0
export CLUSTER_LAUNCH_MODE=ftccl CLUSTER_SCHEDULE=SLURM
export ENABLE_REGULAR_NOTIFY=false ENABLE_HW_CHECK=false ENABLE_NHC_FAULT_HANDLE=false ENABLE_SLURM_CHECK=false
export MEGATRON_SCRIPT_PATH="$lab/experiment/train_config.json"
export WORK_DIR="${NK_ROOT:?}" LOG_DIR="$NK_ROOT"
export BLACKLIST_PERSISTENCE_PATH="$NK_ROOT/blacklist.json" BLACKLIST_PERSISTENCE_BACKUP_PATH="$NK_ROOT/blacklist.bak.json"
unset FEISHU_WEBHOOK_URL PYTHON_EXEC LD_PRELOAD FTCCL_RECOVERY_MODE
