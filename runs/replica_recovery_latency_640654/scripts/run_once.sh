#!/usr/bin/env bash
set -euo pipefail
ROOT=${ROOT:-/public/home/scnethpc26107/sdr/ftccl-lxc}
EXP_DIR=${EXP_DIR:-$ROOT/runs/replica_recovery_latency_640654}
JOB_ID=${JOB_ID:-640654}
NODELIST=${NODELIST:-n14r3n01,n14r4n03}
WORLD_SIZE=${WORLD_SIZE:-16}
HSDP_INSTANCES=${HSDP_INSTANCES:-8}
TP=${TP:-1}
PP=${PP:-1}
CP=${CP:-1}
EP=${EP:-1}
TRAIN_ITERS=${TRAIN_ITERS:-40}
FAILURE_EVENTS=${FAILURE_EVENTS:-1}
FAILURE_REPLICA=${FAILURE_REPLICA:-random}
MASTER_PORT=${MASTER_PORT:-30780}
TIMEOUT_SECONDS=${TIMEOUT_SECONDS:-1200}
RUN_ID=${RUN_ID:-$(date +%Y%m%d_%H%M%S)}
LOG_DIR="$EXP_DIR/logs/$RUN_ID"
RESULT_DIR="$EXP_DIR/results"
STAGE_LOG="$LOG_DIR/stage.log"
mkdir -p "$LOG_DIR" "$RESULT_DIR"
cd "$ROOT"
source "$ROOT/env.sh"
export SLURM_JOB_ID="$JOB_ID"
export SLURM_JOB_NODELIST="$NODELIST"
export FTCCL_WORLD_SIZE="$WORLD_SIZE"
export FTCCL_HSDP_INSTANCES="$HSDP_INSTANCES"
export FTCCL_TP="$TP"
export FTCCL_PP="$PP"
export FTCCL_CP="$CP"
export FTCCL_EP="$EP"
export FTCCL_REAL_KILL_ITERS="$TRAIN_ITERS"
export FTCCL_MASTER_PORT="$MASTER_PORT"
export FTCCL_TIMEOUT_SECONDS="$TIMEOUT_SECONDS"
export MEGATRON_SKIP_UNIFIED_MEMORY_BUILD=${MEGATRON_SKIP_UNIFIED_MEMORY_BUILD:-1}
{
  echo "START=$(date '+%F %T')"
  echo "RUN_ID=$RUN_ID"
  echo "JOB_ID=$JOB_ID"
  echo "NODELIST=$NODELIST"
  echo "WORLD_SIZE=$WORLD_SIZE"
  echo "HSDP_INSTANCES=$HSDP_INSTANCES"
  echo "MODEL_NAME=${MODEL_NAME:-small_gpt}"
  echo "FTCCL_NUM_LAYERS=${FTCCL_NUM_LAYERS:-2}"
  echo "FTCCL_HIDDEN_SIZE=${FTCCL_HIDDEN_SIZE:-128}"
  echo "FTCCL_FFN_HIDDEN_SIZE=${FTCCL_FFN_HIDDEN_SIZE:-512}"
  echo "FTCCL_NUM_ATTENTION_HEADS=${FTCCL_NUM_ATTENTION_HEADS:-4}"
  echo "FTCCL_NUM_QUERY_GROUPS=${FTCCL_NUM_QUERY_GROUPS:-}"
  echo "FTCCL_SEQ_LENGTH=${FTCCL_SEQ_LENGTH:-64}"
  echo "FTCCL_GLOBAL_BATCH_SIZE=${FTCCL_GLOBAL_BATCH_SIZE:-}"
  echo "FTCCL_SEQUENCE_PARALLEL=${FTCCL_SEQUENCE_PARALLEL:-}"
  echo "FTCCL_HSDP_SNAPSHOT_DEVICE=${FTCCL_HSDP_SNAPSHOT_DEVICE:-cpu}"
  echo "TP=$TP"
  echo "PP=$PP"
  echo "CP=$CP"
  echo "EP=$EP"
  echo "TRAIN_ITERS=$TRAIN_ITERS"
  echo "FAILURE_EVENTS=$FAILURE_EVENTS"
  echo "FAILURE_REPLICA=$FAILURE_REPLICA"
  echo "MASTER_PORT=$MASTER_PORT"
  timeout "$TIMEOUT_SECONDS" ftccl_midware_dcu/scripts/run_megatron_hsdp_multinode.sh \
    --failure-events "$FAILURE_EVENTS" \
    --failure-replica "$FAILURE_REPLICA"
  rc=$?
  echo "END=$(date '+%F %T') RC=$rc"
  exit $rc
} 2>&1 | tee "$STAGE_LOG"
python3 "$EXP_DIR/scripts/parse_latency_to_xlsx.py" \
  --stage-log "$STAGE_LOG" \
  --output-xlsx "$RESULT_DIR/replica_recovery_latency_${RUN_ID}.xlsx" \
  --output-json "$RESULT_DIR/replica_recovery_latency_${RUN_ID}.json"
