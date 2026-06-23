#!/usr/bin/env bash
#SBATCH -p hpctest06
#SBATCH -N 1
#SBATCH --ntasks-per-node=8
#SBATCH --gres=dcu:8
#SBATCH --cpus-per-task=8
#SBATCH --mem=470G
#SBATCH -t 02:00:00
#SBATCH -J ftccl_lxc8_realkill
#SBATCH -o /public/home/scnethpc26107/sdr/ftccl-lxc/runs/jobs/%x_%j.out
#SBATCH -e /public/home/scnethpc26107/sdr/ftccl-lxc/runs/jobs/%x_%j.err

set -euo pipefail
source /public/home/scnethpc26107/sdr/ftccl-lxc/env.sh
cd /public/home/scnethpc26107/sdr/ftccl-lxc

JOB_DIR="runs/jobs/${SLURM_JOB_ID}_megatron_hsdp_multinode"
mkdir -p "${JOB_DIR}"

echo "FTCCL_LXC_JOB_START job=${SLURM_JOB_ID} nodelist=${SLURM_NODELIST} host=$(hostname) date=$(date -Is)"
echo "FTCCL_LXC_RESOURCES world=8 instances=4 partition=hpctest06 mem=470G gres=dcu:8"

python3 -m py_compile \
  ftccl_midware_dcu/python/ftccl_megatron_patch/state.py \
  ftccl_midware_dcu/python/ftccl_megatron_patch/runtime.py \
  ftccl_midware_dcu/scripts/run_megatron_hsdp_real_kill_demo.py

export SLURM_JOB_NODELIST
export FTCCL_WORLD_SIZE=8
export FTCCL_HSDP_INSTANCES=4
export FTCCL_REAL_KILL_ITERS=40
export FTCCL_MASTER_PORT=$((31000 + SLURM_JOB_ID % 1000))

stage_log="${JOB_DIR}/stage_1111_8dcu_mw_realkill_submit_${SLURM_JOB_ID}.log"
echo "FTCCL_LXC_STAGE_LOG ${stage_log}"
timeout 1200 ftccl_midware_dcu/scripts/run_megatron_hsdp_multinode.sh \
  --failure-events 1 \
  --failure-replica random \
  >> "${stage_log}" 2>&1

echo "FTCCL_LXC_JOB_DONE job=${SLURM_JOB_ID} date=$(date -Is)"
