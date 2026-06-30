#!/usr/bin/env bash
set -euo pipefail
cd /public/home/scnethpc26107/sdr/ftccl-lxc/Megatron-LM/examples/llama
RUN_ROOT=/public/home/scnethpc26107/sdr/ftccl-lxc/Megatron-LM/examples/llama/runs/llama70B_ckpt_635584
mkdir -p "${RUN_ROOT}"
HOSTFILE=${HOSTFILE:-hostfile_635584}
NODES=${NODES:-256}
COMMON=(--tp=8 --pp=2 --cp=1 --sp=1 --train-iters=1 --eval-iters=1 --eval-interval=1000 --save-interval=1 --global-batch-size=512 --micro-batch-size=1)
run_case() {
  local name=$1; shift
  local log="${RUN_ROOT}/${name}.driver.log"
  local ckpt="${RUN_ROOT}/${name}.ckpt"
  rm -rf "${ckpt}"
  echo "===== ${name} start $(date +%F %T) =====" | tee -a "${RUN_ROOT}/summary.log"
  echo "command: bash run_llama70B.sh ${HOSTFILE} ${NODES} ${COMMON[*]} --checkpoint_path=${ckpt} $*" | tee -a "${RUN_ROOT}/summary.log"
  bash run_llama70B.sh "${HOSTFILE}" "${NODES}" "${COMMON[@]}" --checkpoint_path="${ckpt}" "$@" > "${log}" 2>&1
  local latest
  latest=$(ls -t log-256nodes-*.log 2>/dev/null | head -1 || true)
  if [[ -n "${latest}" ]]; then
    cp "${latest}" "${RUN_ROOT}/${name}.megatron.log"
    grep -h "\[ckpt-metric\]" "${RUN_ROOT}/${name}.megatron.log" | tee -a "${RUN_ROOT}/summary.log" || true
  fi
  echo "===== ${name} done $(date +%F %T) =====" | tee -a "${RUN_ROOT}/summary.log"
}
run_case dp_save --parallel-mode=dp --zero=1 --ckpt-mode=save --ckpt-format=torch --no-save-optim --no-save-rng
run_case dp_load --parallel-mode=dp --zero=1 --ckpt-mode=load --ckpt-format=torch --no-load-optim --no-load-rng
run_case hsdp_z2_save --parallel-mode=hsdp --zero=2 --num-distributed-optimizer-instances=64 --ckpt-mode=save --ckpt-format=fsdp_dtensor --no-save-optim --no-save-rng
run_case hsdp_z2_load --parallel-mode=hsdp --zero=2 --num-distributed-optimizer-instances=64 --ckpt-mode=load --ckpt-format=fsdp_dtensor --no-load-optim --no-load-rng
run_case hsdp_z3_save --parallel-mode=hsdp --zero=3 --num-distributed-optimizer-instances=64 --ckpt-mode=save --ckpt-format=fsdp_dtensor --no-save-optim --no-save-rng
run_case hsdp_z3_load --parallel-mode=hsdp --zero=3 --num-distributed-optimizer-instances=64 --ckpt-mode=load --ckpt-format=fsdp_dtensor --no-load-optim --no-load-rng
