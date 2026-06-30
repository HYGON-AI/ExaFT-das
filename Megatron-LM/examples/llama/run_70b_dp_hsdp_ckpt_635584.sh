#!/usr/bin/env bash
set -euo pipefail
cd /public/home/scnethpc26107/sdr/ftccl-lxc/Megatron-LM/examples/llama
LOG_BASE=/public/home/scnethpc26107/sdr/ftccl-lxc/Megatron-LM/examples/llama/logs
RUN_ROOT=${LOG_BASE}/llama70B_dp_hsdp_ckpt_635584
mkdir -p "${RUN_ROOT}"
HOSTFILE=${HOSTFILE:-hostfile_635584}
NODES=${NODES:-256}
COMMON=(--tp=8 --pp=4 --cp=1 --sp=1 --train-iters=4 --eval-iters=0 --eval-interval=1000000 --save-interval=4 --global-batch-size=512 --micro-batch-size=1)
run_case() {
  local name=$1
  local ckpt=$2
  shift 2
  local log="${RUN_ROOT}/${name}.driver.log"
  echo "===== ${name} start $(date) =====" | tee -a "${RUN_ROOT}/summary.log"
  echo "command: bash run_llama70B.sh ${HOSTFILE} ${NODES} ${COMMON[*]} --checkpoint_path=${ckpt} $*" | tee -a "${RUN_ROOT}/summary.log"
  bash run_llama70B.sh "${HOSTFILE}" "${NODES}" "${COMMON[@]}" --checkpoint_path="${ckpt}" "$@" > "${log}" 2>&1
  local latest
  latest=$(ls -t "${LOG_BASE}"/log-256nodes-*.log 2>/dev/null | head -1 || true)
  if [[ -n "${latest}" ]]; then
    cp "${latest}" "${RUN_ROOT}/${name}.megatron.log"
    grep -h "\[ckpt-metric\]\|save-checkpoint\|load-checkpoint\|successfully saved\|successfully loaded\|iteration        4/" "${RUN_ROOT}/${name}.megatron.log" | tee -a "${RUN_ROOT}/summary.log" || true
  fi
  echo "===== ${name} done $(date) =====" | tee -a "${RUN_ROOT}/summary.log"
}
DP_CKPT=${RUN_ROOT}/dp.ckpt
Z2_CKPT=${RUN_ROOT}/zero2.ckpt
Z3_CKPT=${RUN_ROOT}/zero3.ckpt
rm -rf "${DP_CKPT}" "${Z2_CKPT}" "${Z3_CKPT}"
run_case dp_save "${DP_CKPT}" --parallel-mode=dp --zero=1 --ckpt-mode=save --ckpt-format=torch_dist --no-save-optim --no-save-rng
run_case dp_load "${DP_CKPT}" --parallel-mode=dp --zero=1 --ckpt-mode=load --ckpt-format=torch_dist --no-load-optim --no-load-rng
run_case zero2_save "${Z2_CKPT}" --parallel-mode=hsdp --zero=2 --num-distributed-optimizer-instances=32 --ckpt-mode=save --ckpt-format=fsdp_dtensor --no-save-optim --no-save-rng
run_case zero2_load "${Z2_CKPT}" --parallel-mode=hsdp --zero=2 --num-distributed-optimizer-instances=32 --ckpt-mode=load --ckpt-format=fsdp_dtensor --no-load-optim --no-load-rng
run_case zero3_save "${Z3_CKPT}" --parallel-mode=hsdp --zero=3 --num-distributed-optimizer-instances=32 --ckpt-mode=save --ckpt-format=fsdp_dtensor --no-save-optim --no-save-rng
run_case zero3_load "${Z3_CKPT}" --parallel-mode=hsdp --zero=3 --num-distributed-optimizer-instances=32 --ckpt-mode=load --ckpt-format=fsdp_dtensor --no-load-optim --no-load-rng
