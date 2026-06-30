#!/usr/bin/env bash
set -euo pipefail
source /public/home/scnethpc26107/sdr/ftccl-lxc/env.sh
source /public/home/scnethpc26107/sdr/ftccl-lxc/ftccl_midware_dcu/scripts/megatron_env.sh
unset CUDA_DEVICE_MAX_CONNECTIONS
export MASTER_ADDR=n14r3n19
export MASTER_PORT=31610
export WORLD_SIZE=16
export LD_PRELOAD=/public/home/scnethpc26107/sdr/ftccl-lxc/ftccl_midware_dcu/build_lxc_hip/libftccl_midware.so
export LD_LIBRARY_PATH=/public/home/scnethpc26107/sdr/ftccl-lxc/custom-rccl-dtk-26.04/build_lxc:/public/software/compiler/dtk-26.04/dcc/gcvm/lib:/public/home/scnethpc26107/.conda/envs/ftccl/lib:/public/home/scnethpc26107/sdr/ftccl-lxc/custom-rccl-dtk-26.04/build_lxc:/public/home/scnethpc26107/sdr/ftccl-lxc/custom-rccl-dtk-26.04/build_lxc:/public/home/scnethpc26107/sdr/ftccl-lxc/custom-rccl-dtk-26.04/build_lxc:/public/software/app/rccl/shca_rdma_plugins/v8/lib:/public/software/mpi/libevent/2.1.8/lib:/public/software/mpi/ucx/1.18.0/dtk-25.04/shca/lib:/public/software/mpi/pmix/4.2.9/lib:/public/software/mpi/hwloc/2.12.0/lib:/public/software/mpi/hpcx/2.18.0/gcc-8.5.0/shca/lib:/public/software/compiler/dtk-26.04/hip/lib:/public/software/compiler/dtk-26.04/llvm/lib:/public/software/compiler/dtk-26.04/lib:/public/software/compiler/dtk-26.04/lib64:/opt/hyhal/lib64:/public/software/compiler/dtk-26.04/opencl/lib:/opt/hyhal/lib/rocprofiler:/opt/hyhal/lib/criu/:/opt/hyhal/lib:/opt/gridview/slurm/lib:/opt/gridview/slurm/lib64:/opt/gridview/munge/lib
export PYTHONPATH=/public/home/scnethpc26107/sdr/ftccl-lxc/ftccl_midware_dcu/python:/public/home/scnethpc26107/sdr/ftccl-lxc/Megatron-LM
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export FTCCL_RECOVERY_MODE=hsdp
export FTCCL_PATCH_ENABLE=1
export FTCCL_BYPASS_ENABLE=1
export FTCCL_BYPASS_DIR=/public/home/scnethpc26107/sdr/ftccl-lxc/runs/jobs/627073_hsdp_e2e_checkpoint_realkill3_fix_timer/sync/megatron-hsdp-multinode/20260625_182636_real-kill
export FTCCL_BYPASS_WORLD_SIZE=16
export FTCCL_BYPASS_TRIGGER_AT_START=0
export FTCCL_BYPASS_VICTIM_MODE=noop
export FTCCL_DETECT_ENABLE=0
export FTCCL_DETECT_CCLD_ENABLE=0
export FTCCL_HSDP_CONTROL_PORT=31611
export FTCCL_FCCL_LIBRARY=/public/home/scnethpc26107/sdr/ftccl-lxc/custom-rccl-dtk-26.04/build_lxc/librccl.so
export NCCL_ALGO=Ring
export NCCL_PROTO=SIMPLE
export NCCL_DEBUG=WARN
export NCCL_DEBUG_SUBSYS=INIT,ENV,NET
export NCCL_MAX_NCHANNELS=32
export NCCL_MIN_NCHANNELS=32
export NCCL_COLLNET_ENABLE=0
export NCCL_CCLD_ENABLE=1
export NCCL_NET_GDR_LEVEL=4
export NCCL_NET_GDR_READ=1
export RCCL_SDMA_COPY_ENABLE=0
export NCCL_IB_HCA=shca_0:1,shca_1:1,shca_2:1,shca_3:1
export NCCL_PXN_DISABLE=0
export RCCL_PXN_GPU_BALANCE=1
export NCCL_PLUGIN_P2P=ib
export NCCL_SOCKET_IFNAME=eno1
export SHCA_DEBUG_MASK=0
export SHCA_CMR_LOG_LEVEL=1
export NCCL_NET_PLUGIN=shca
export UCX_IB_NUM_PATHS=1
export C10D_USE_IPV6=0
export C10D_SOCKET_IFNAME=eno1
export HSA_FORCE_FINE_GRAIN_PCIE=1
export OMP_NUM_THREADS=1
export GLOG_minloglevel=3
export TORCHDYNAMO_DISABLE=1
export MEGATRON_HOME=/public/home/scnethpc26107/sdr/ftccl-lxc/Megatron-LM
export FTCCL_HSDP_RECOVERY_STRATEGY=checkpoint
if [[ "${FTCCL_HSDP_DISABLE_MIDDLEWARE:-0}" == "1" ]]; then
  unset LD_PRELOAD
  export FTCCL_PATCH_ENABLE=0
  export PYTHONPATH=${MEGATRON_HOME}
fi
rank=${OMPI_COMM_WORLD_RANK:?}
local_rank=${OMPI_COMM_WORLD_LOCAL_RANK:-0}
node_rank=${OMPI_COMM_WORLD_NODE_RANK:-0}
host=$(hostname)
export RANK=${rank}
export LOCAL_RANK=${local_rank}
export NODE_RANK=${node_rank}
export HIP_VISIBLE_DEVICES=${FTCCL_DCU_VISIBLE_DEVICES_ORDER:-0,1,5,4,2,3,7,6}
mkdir -p /public/home/scnethpc26107/sdr/ftccl-lxc/runs/jobs/627073_hsdp_e2e_checkpoint_realkill3_fix_timer/sync/megatron-hsdp-multinode/20260625_182636_real-kill /public/home/scnethpc26107/sdr/ftccl-lxc/runs/jobs/627073_hsdp_e2e_checkpoint_realkill3_fix_timer/logs/megatron-hsdp-multinode/20260625_182636_real-kill
log_file=/public/home/scnethpc26107/sdr/ftccl-lxc/runs/jobs/627073_hsdp_e2e_checkpoint_realkill3_fix_timer/logs/megatron-hsdp-multinode/20260625_182636_real-kill/rank${rank}.log
proc_file=/public/home/scnethpc26107/sdr/ftccl-lxc/runs/jobs/627073_hsdp_e2e_checkpoint_realkill3_fix_timer/sync/megatron-hsdp-multinode/20260625_182636_real-kill/rank_process.${rank}.json
exit_file=/public/home/scnethpc26107/sdr/ftccl-lxc/runs/jobs/627073_hsdp_e2e_checkpoint_realkill3_fix_timer/sync/megatron-hsdp-multinode/20260625_182636_real-kill/rank_exit.${rank}
setsid /public/home/scnethpc26107/.conda/envs/ftccl/bin/python3 /public/home/scnethpc26107/sdr/ftccl-lxc/Megatron-LM/pretrain_gpt.py --num-layers 2 --hidden-size 128 --ffn-hidden-size 512 --num-attention-heads 4 --seq-length 64 --max-position-embeddings 64 --transformer-impl transformer_engine --attention-backend auto --micro-batch-size 1 --global-batch-size 16 --train-iters 300 --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.95 --init-method-std 0.006 --clip-grad 1.0 --bf16 --lr 2.0e-4 --lr-decay-style cosine --min-lr 2.0e-5 --lr-warmup-fraction 0.01 --lr-decay-iters 300 --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1 --expert-model-parallel-size 1 --cuda-graph-impl none --use-megatron-fsdp --data-parallel-sharding-strategy optim_grads_params --num-distributed-optimizer-instances 8 --use-distributed-optimizer --no-gradient-accumulation-fusion --calculate-per-token-loss --ckpt-format fsdp_dtensor --mock-data --tokenizer-type NullTokenizer --vocab-size 4096 --data-cache-path /public/home/scnethpc26107/sdr/ftccl-lxc/runs/jobs/627073_hsdp_e2e_checkpoint_realkill3_fix_timer/logs/megatron-hsdp-multinode/20260625_182636_real-kill/cache --split 99,1,0 --no-create-attention-mask-in-dataloader --no-mmap-bin-files --num-workers 0 --log-interval 1 --save-interval 4 --eval-interval 1000 --eval-iters 0 --tensorboard-dir /public/home/scnethpc26107/sdr/ftccl-lxc/runs/jobs/627073_hsdp_e2e_checkpoint_realkill3_fix_timer/logs/megatron-hsdp-multinode/20260625_182636_real-kill/tb --save /public/home/scnethpc26107/sdr/ftccl-lxc/runs/jobs/627073_hsdp_e2e_checkpoint_realkill3_fix_timer/logs/megatron-hsdp-multinode/20260625_182636_real-kill/checkpoints --load /public/home/scnethpc26107/sdr/ftccl-lxc/runs/jobs/627073_hsdp_e2e_checkpoint_realkill3_fix_timer/logs/megatron-hsdp-multinode/20260625_182636_real-kill/checkpoints --use-checkpoint-opt-param-scheduler --rank "${rank}" --world-size "${WORLD_SIZE}" --local-rank "${local_rank}" --dist-url "tcp://${MASTER_ADDR}:${MASTER_PORT}" > "${log_file}" 2>&1 &
child=$!
pgid=$(ps -o pgid= -p ${child} | tr -d ' ')
tmp=${proc_file}.tmp.$$
printf '{"rank":%s,"host":"%s","pid":%s,"pgid":%s,"local_rank":%s,"node_rank":%s}
' "${rank}" "${host}" "${child}" "${pgid}" "${local_rank}" "${node_rank}" > "${tmp}"
mv "${tmp}" "${proc_file}"
set +e
wait ${child}
status=$?
printf '%s\n' ${status} > ${exit_file}.tmp.$$
mv ${exit_file}.tmp.$$ ${exit_file}
exit ${status}
