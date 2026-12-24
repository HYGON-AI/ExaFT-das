#!/usr/bin/env bash
# Source in the private controller process only. Containers get the Bridge environment.
lab=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$lab:$lab/experiment:$lab/stack/cm:$lab/stack/exaft/scripts:$lab/stack/exaft/python:$lab/stack/lib"
export EXAFT_PATCH_ENABLE=0 EXAFT_BYPASS_ENABLE=0 EXAFT_DETECT_ENABLE=0 EXAFT_HSDP_RECOVERY_WATCHER=0
export CLUSTER_LAUNCH_MODE=exaft CLUSTER_SCHEDULE=SLURM
export ENABLE_REGULAR_NOTIFY=false ENABLE_HW_CHECK=false ENABLE_NHC_FAULT_HANDLE=false ENABLE_SLURM_CHECK=false
export MEGATRON_SCRIPT_PATH="$lab/experiment/train_config.json"
export WORK_DIR="${NK_ROOT:?}" LOG_DIR="$NK_ROOT"
export BLACKLIST_PERSISTENCE_PATH="$NK_ROOT/blacklist.json" BLACKLIST_PERSISTENCE_BACKUP_PATH="$NK_ROOT/blacklist.bak.json"
unset FEISHU_WEBHOOK_URL PYTHON_EXEC LD_PRELOAD EXAFT_RECOVERY_MODE
