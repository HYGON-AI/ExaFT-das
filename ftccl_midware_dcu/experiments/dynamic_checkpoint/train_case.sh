#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
set -euo pipefail
umask 002
local_ranks=$1
steps=$2
batch=$3
shift 3
case_dir=$FTCCL_VALIDATION_DIR
scripts=/workspace/FTCCL-main/ftccl_midware_dcu/scripts
recipe=/workspace/Megatron-bridge-das/tutorials/recipes/llama/02_pretrain_with_yaml.py
validation=/opt/validation/experiments/dynamic_checkpoint
export PYTHON_EXEC="$validation/observe_worker.sh"

if [[ " $* " == *" model.deterministic_mode=true "* ]]; then
    export NCCL_ALGO=Ring CUBLAS_WORKSPACE_CONFIG=:4096:8
fi
nodes=${FTCCL_TEST_NODES:-1}
node_rank=${FTCCL_TEST_NODE_RANK:-0}
world=$((local_ranks * nodes))

mkdir -p "$case_dir"
session=(--standalone)
if (( nodes > 1 )); then
    session=(--nnodes="$nodes" --node-rank="$node_rank" --master-addr="$FTCCL_TEST_MASTER" --master-port="$FTCCL_TEST_PORT"
        --rdzv-backend=static --rdzv-id="${FTCCL_TEST_PORT}-${case_dir##*/}")
fi
launcher=(python3 -u -m torch.distributed.run)
if [[ -n ${FTCCL_TEST_FAULT:-}${FTCCL_TEST_FAULT_PLAN:-} ]]; then
    if [[ -n ${FTCCL_DYNAMIC_CONTROL_CONFIG:-} ]]; then
        python3 - "$FTCCL_DYNAMIC_CONTROL_CONFIG" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as source:
    cm = json.load(source).get("cluster_manager")
if cm is not None and cm.get("experiment") is not True:
    raise SystemExit("Fault injection requires the Cluster Manager risk history to be in experiment mode")
PY
    fi
    export FTCCL_DYNAMIC_RECOVERY_DIR="$case_dir/control"
    mkdir -p "$FTCCL_DYNAMIC_RECOVERY_DIR"
    attempts=1
    if [[ -n ${FTCCL_TEST_FAULT_PLAN:-} ]]; then
        attempts=$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "$FTCCL_TEST_FAULT_PLAN")
    fi
    launcher=(python3 -u "$scripts/run_megatron_bridge_dynamic_checkpoint_recovery.py" --max-restarts="$attempts" --monitor-interval=1)
fi
suffix=
if (( nodes > 1 )); then
    suffix=".$node_rank"
fi
printf '{}\n' > "$case_dir/empty$suffix.yaml"
command=("${launcher[@]}" "${session[@]}" --nproc-per-node="$local_ranks" --no-python
    bash "$scripts/run_megatron_hsdp_multinode.sh" --recovery-strategy Dynamic_Checkpoint
    "$recipe" --config-file "$case_dir/empty$suffix.yaml"
    train.global_batch_size="$batch" train.micro_batch_size=1 train.train_iters="$steps"
    model.seq_length=512 dataset.seq_length=512 dataset.num_workers=0
    model.cross_entropy_loss_fusion=false model.apply_rope_fusion=false
    validation.eval_iters=0 validation.eval_interval=10000
    scheduler.lr_warmup_iters=2 scheduler.lr_decay_iters=6 rng.seed=1234
    checkpoint.fully_parallel_save=true checkpoint.most_recent_k=2
    checkpoint.save_optim=true checkpoint.save_rng=true checkpoint.load_optim=true checkpoint.load_rng=true
    checkpoint.save_interval=2 checkpoint.save="$case_dir/checkpoints" checkpoint.load=null
    logger.log_interval=1 logger.tensorboard_dir=null logger.save_config_filepath="$case_dir/config$suffix.yaml"
    "$@")
printf '%q ' "${command[@]}" > "$case_dir/command$suffix.sh"
printf '\n' >> "$case_dir/command$suffix.sh"

cleanup_checkpoints() {
    local saved="$case_dir/checkpoints"
    [[ -d "$saved" ]] || return 0
    {
        du -sb -- "$saved"
        find "$saved" -mindepth 1 -maxdepth 1 -printf '%f\n' | sort
        rm -rf -- "$saved" && test ! -e "$saved" && printf 'removed %s\n' "$saved"
    } > "$case_dir/cleanup.log" 2>&1
}

publisher=
if (( node_rank == 0 )) && [[ -n ${FTCCL_TEST_STAGE6:-} ]]; then
    trap '
        if [[ -n "$publisher" ]]; then
            kill "$publisher" 2>/dev/null || true
            wait "$publisher" 2>/dev/null || true
        fi
        cleanup_checkpoints || exit 1
    ' EXIT
    if [[ -r "$case_dir/controller.json" ]]; then
        TZ=UTC python3 "$validation/stage6/cm_trial.py" publish "$case_dir" > "$case_dir/cm-publisher.log" 2>&1 &
        publisher=$!
    fi
fi
"${command[@]}" > "$case_dir/training$suffix.log" 2>&1
if (( node_rank == 0 )); then
    publisher_exit=0
    if [[ -n "$publisher" ]]; then
        touch "$case_dir/stage6-training-exited"
        wait "$publisher" || publisher_exit=$?
        publisher=
    fi
    if [[ -n ${FTCCL_TEST_STAGE5:-} ]]; then
        python3 "$validation/verify_stage5.py" "$case_dir" "$world" "$steps"
        compare_exit=0
        if [[ -n ${FTCCL_TEST_REFERENCE:-} ]]; then
            python3 "$validation/verify_stage5.py" "$case_dir" "$world" "$steps" "$FTCCL_TEST_REFERENCE" || compare_exit=$?
        fi
        if [[ -n ${FTCCL_TEST_STAGE6:-} && -r "$case_dir/controller.json" ]] && (( publisher_exit == 0 && compare_exit == 0 )); then
            python3 "$validation/stage6/cm_trial.py" verify "$case_dir" || publisher_exit=$?
        fi
        cleanup_checkpoints
        if (( compare_exit != 0 )); then
            exit "$compare_exit"
        fi
        exit "$publisher_exit"
    elif [[ -n ${FTCCL_TEST_FAULT:-} ]]; then
        python3 "$validation/verify_recovery.py" "$case_dir" "$FTCCL_TEST_REFERENCE" "$world" "$steps"
    else
        python3 "$validation/verify_case.py" "$case_dir" "$world" "${FTCCL_LAST_SAVE:-$steps}" 2 "$batch" \
            "${FTCCL_FIRST_SAVE:-2}" "${FTCCL_VERIFY_CONTENT:-inventory}"
    fi
fi
