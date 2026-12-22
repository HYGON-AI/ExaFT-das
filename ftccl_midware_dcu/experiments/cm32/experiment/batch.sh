#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
#SBATCH --job-name=ftccl-cm32
#SBATCH -N32
#SBATCH --no-kill
set -euo pipefail
export PATH="$NK_INSTALL/bin:$NK_INSTALL/sbin:$NK_MUNGE/bin:$PATH"
export LD_LIBRARY_PATH="$NK_INSTALL/lib:$NK_INSTALL/lib/slurm:$NK_MUNGE/lib"
export SLURM_CONF="$NK_ROOT/slurm.conf"
export WS_CASE WS_PRIMARY="$NK_A" WS_PEER="$NK_B" WS_SPARE="$NK_C"
export WS_INJECT_STEP=9 WS_LEASES="$NK_ROOT/leases"
[[ $(hostname -s) == "$NK_A" && "$SLURM_JOB_ID" == "$NK_FIRST" ]]
[[ $WS_CASE != healthy ]] || export WS_INJECT_STEP=-1
cd "$NK_ROOT"
source "$NK_KIT/../env.sh"
mkdir -m 700 "$WS_LEASES"
echo "BATCH job=$SLURM_JOB_ID pid=$$ nodes=$SLURM_JOB_NODELIST date=$(date -Is)"
exec python3 -Bu "$lab/stack/cm/cluster_manager/main.py" \
    --nodes_num 32 --slots 8 --exec "$NK_KIT/prepare_node.sh" --hostfile "$NK_ROOT/allowed.hosts" \
    --job_id "$SLURM_JOB_ID" --job_name ftccl-cm32 --sbatch_script "$NK_KIT/batch.sh" \
    --ftccl-args --recovery-strategy Warm_Standby --master-port "$((NK_PORT+270))" \
    --ready-timeout 1080 --activation-timeout 540 --heartbeat-timeout 180 \
    /opt/ws7/deepseek.py \
    --config-file "/opt/ws7/deepseek.yaml" "ddp.reduce_scatter_with_fp32_accumulation=$WS_ACCUM" \
    'model.transformer.attention_backend={_target_:megatron.core.transformer.enums.AttnBackend,_args_:[4],_call_:true,_name_:local}'
