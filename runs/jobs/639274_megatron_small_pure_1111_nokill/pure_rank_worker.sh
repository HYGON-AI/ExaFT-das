#!/usr/bin/env bash
set -euo pipefail
source /public/home/scnethpc26107/sdr/ftccl-lxc/env.sh
unset LD_PRELOAD
export FTCCL_PATCH_ENABLE=0
export FTCCL_RECOVERY_MODE=dp
export RANK=${OMPI_COMM_WORLD_RANK}
export LOCAL_RANK=${OMPI_COMM_WORLD_LOCAL_RANK}
export WORLD_SIZE=${OMPI_COMM_WORLD_SIZE}
export LOCAL_WORLD_SIZE=${OMPI_COMM_WORLD_LOCAL_SIZE}
export MASTER_ADDR=n14r3n03
export MASTER_PORT=30841
export PYTHONPATH=/public/home/scnethpc26107/sdr/ftccl-lxc/Megatron-LM:/public/home/scnethpc26107/sdr/dcu_megatron-core_v0.15.0:${PYTHONPATH:-}
cd /public/home/scnethpc26107/sdr/ftccl-lxc
exec python3 /public/home/scnethpc26107/sdr/ftccl-lxc/Megatron-LM/pretrain_gpt.py \
  --num-layers 2 --hidden-size 128 --ffn-hidden-size 512 --num-attention-heads 4 \
  --seq-length 64 --max-position-embeddings 64 --transformer-impl transformer_engine \
  --attention-backend auto --micro-batch-size 1 --global-batch-size 256 --train-iters 4 \
  --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.95 --init-method-std 0.006 \
  --clip-grad 1.0 --bf16 --lr 2.0e-4 --lr-decay-style cosine --min-lr 2.0e-5 \
  --lr-warmup-fraction 0.01 --lr-decay-iters 4 --tensor-model-parallel-size 1 \
  --pipeline-model-parallel-size 1 --context-parallel-size 1 --expert-model-parallel-size 1 \
  --cuda-graph-impl none --use-megatron-fsdp --data-parallel-sharding-strategy optim_grads_params \
  --num-distributed-optimizer-instances 128 --use-distributed-optimizer \
  --no-gradient-accumulation-fusion --calculate-per-token-loss --ckpt-format fsdp_dtensor \
  --mock-data --tokenizer-type NullTokenizer --vocab-size 4096 --data-cache-path /public/home/scnethpc26107/sdr/ftccl-lxc/runs/jobs/639274_megatron_small_pure_1111_nokill/cache \
  --split 99,1,0 --no-create-attention-mask-in-dataloader --no-mmap-bin-files --num-workers 0 \
  --log-interval 1 --save-interval 1000 --eval-interval 1000 --eval-iters 0 \
  --rank ${RANK} --world-size ${WORLD_SIZE} --local-rank ${LOCAL_RANK} \
  --dist-url tcp://${MASTER_ADDR}:${MASTER_PORT}
