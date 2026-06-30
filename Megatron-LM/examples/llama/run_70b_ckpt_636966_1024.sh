#!/usr/bin/env bash
set -euo pipefail
cd /public/home/scnethpc26107/sdr/ftccl-lxc/Megatron-LM/examples/llama
LOG_BASE=/public/home/scnethpc26107/sdr/ftccl-lxc/Megatron-LM/examples/llama/logs
RUN_ROOT=${LOG_BASE}/llama70B_ckpt_636966_1024
mkdir -p "${RUN_ROOT}"
export MCORE_FORCE_REDUCE_SCATTER_CKPT_PLAN=0
export MCORE_CKPT_PLAN_FILE_GATHER=1
HOSTFILE=${HOSTFILE:-hostfile_636966}
NODES=${NODES:-1024}
COMMON=(--tp=8 --pp=8 --cp=1 --sp=1 --train-iters=4 --eval-iters=0 --eval-interval=1000000 --save-interval=4 --global-batch-size=512 --micro-batch-size=1)
run_case() {
  local name=$1
  local ckpt=$2
  shift 2
  local log="${RUN_ROOT}/${name}.driver.log"
  echo "===== ${name} start $(date) =====" | tee -a "${RUN_ROOT}/summary.log"
  echo "command: bash run_llama70B.sh ${HOSTFILE} ${NODES} ${COMMON[*]} --checkpoint_path=${ckpt} $*" | tee -a "${RUN_ROOT}/summary.log"
  bash run_llama70B.sh "${HOSTFILE}" "${NODES}" "${COMMON[@]}" --checkpoint_path="${ckpt}" "$@" > "${log}" 2>&1
  local status=$?
  local latest
  latest=$(ls -t "${LOG_BASE}"/log-1024nodes-*.log 2>/dev/null | head -1 || true)
  if [[ -n "${latest}" ]]; then
    cp "${latest}" "${RUN_ROOT}/${name}.megatron.log"
    grep -h "\[ckpt-metric\]\|save-checkpoint\|load-checkpoint\|successfully saved\|successfully loaded\|iteration        4/" "${RUN_ROOT}/${name}.megatron.log" | tee -a "${RUN_ROOT}/summary.log" || true
  fi
  echo "===== ${name} done status=${status} $(date) =====" | tee -a "${RUN_ROOT}/summary.log"
  return ${status}
}
DP_CKPT=${RUN_ROOT}/dp.ckpt
HSDP_CKPT=${RUN_ROOT}/hsdp.ckpt
rm -rf "${DP_CKPT}" "${HSDP_CKPT}"
run_case dp_save "${DP_CKPT}" --parallel-mode=dp --zero=1 --ckpt-mode=save --ckpt-format=torch_dist --no-ckpt-fully-parallel-save --no-save-optim --no-save-rng
run_case dp_load "${DP_CKPT}" --parallel-mode=dp --zero=1 --ckpt-mode=load --ckpt-format=torch_dist --no-ckpt-fully-parallel-save --no-load-optim --no-load-rng
run_case hsdp_save "${HSDP_CKPT}" --parallel-mode=hsdp --zero=2 --num-distributed-optimizer-instances=64 --ckpt-mode=save --ckpt-format=fsdp_dtensor --no-save-optim --no-save-rng
run_case hsdp_load "${HSDP_CKPT}" --parallel-mode=hsdp --zero=2 --num-distributed-optimizer-instances=64 --ckpt-mode=load --ckpt-format=fsdp_dtensor --no-load-optim --no-load-rng
