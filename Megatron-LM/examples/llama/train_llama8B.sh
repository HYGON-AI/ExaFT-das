#!/bin/bash

INITIALIZATION_ARGS=( --num-workers 2)

for para in $*
do
    if [[ $para == --data_path* ]];then
        data_path=${para#*=}
    elif [[ $para == --tokenizer_path* ]];then
        tokenizer_path=${para#*=}
    elif [[ $para == --checkpoint_path* ]];then
        checkpoint_path=${para#*=}
    elif [[ $para == --launch_with_binding* ]];then
        launch_with_binding=${para#*=}
    elif [[ $para == --profiling* ]];then
        profiling=${para#*=}
    elif [[ $para == --reproduce* ]];then
        INITIALIZATION_ARGS=( --reproduce --num-workers 0)
        export MIOPEN_DEBUG_CONVOLUTION_DETERMINISTIC=1  # miopen 确定算法打开
        export ROCBLAS_ATOMICS_MOD=0                     # rocblas 关闭原子操作
        # 关闭miopen中的atomic操作算法, 只保留gemm算法
        export MIOPEN_DEBUG_CONV_FFT=0
        export MIOPEN_DEBUG_CONV_DIRECT=0
        export MIOPEN_DEBUG_CONV_GEMM=1
        export MIOPEN_DEBUG_CONV_WINOGRAD=0
        export MIOPEN_DEBUG_CONV_IMPLICIT_GEMM=0
    fi
done

# data path
DATA_PATH=${data_path:-MOCK}
TOKENIZER_MODEL_PATH=${tokenizer_path:-MOCK}
CHECKPOINT_PATH=${checkpoint_path:-./ckpt}
profiling=${profiling:-none}

# 运行环境参数
DIST_URL=${1}
DIST_PORT=${2}
RANK=$OMPI_COMM_WORLD_RANK
LOCAL_RANK=$OMPI_COMM_WORLD_LOCAL_RANK
WORLD_SIZE=$OMPI_COMM_WORLD_SIZE
CURRENT_DIR=$( cd "$( dirname "$0" )" && pwd )
MEGATRON_PATH=$( dirname $( dirname ${CURRENT_DIR}))
export PYTHONPATH=${MEGATRON_PATH}/Megatron-LM:$PYTHONPATH

# default env
export GLOG_minloglevel=3
export CUDA_DEVICE_MAX_CONNECTIONS=1
export HSA_FORCE_FINE_GRAIN_PCIE=1
export OMP_NUM_THREADS=1
export GPU_MAX_HW_QUEUES=20

#增加编译缓存
export cache_size_limit=64

TP=1
PP=1 #16
CP=1 # 1
DP=$((${WORLD_SIZE} / ${TP} / ${CP} / ${PP}))
# GBS=$((144 * ${DP})) # 128*$DP
# LR=$(($GBS / 1152 * (0.00008))
# GBS=9216
# LR=6.40E-04
# GBS=4608
# LR=3.20E-04
# GBS=2304
# LR=1.60E-04
GBS=128
LR=8E-05
WARMUP=1 # $((8000 * 1152 / $GBS))

# GBS   lr      warmup   dcu    tp/pp/cp/dp     node
# 1152 8.00E-05 8000            8/14/2/8         224  256
# 2304 1.60E-04 4000            8/14/2/16        448  512
# 4608 3.20E-04 2000            8/14/2/32        896  1024
# 9216 6.40E-04 1000            8/14/2/64        1792 1536 2048

DISTRIBUTED_ARGS=(
    --rank ${RANK}
    --world-size ${WORLD_SIZE}
    --local-rank ${LOCAL_RANK}
    --dist-url tcp://${DIST_URL}:${DIST_PORT}
)

GPT_MODEL_ARGS=(
    --seq-length 4096 # 4096
    --num-layers 32
    --hidden-size 4096
    --ffn-hidden-size 14336
    --num-attention-heads 32
    --max-position-embeddings 131072
    --group-query-attention
    --num-query-groups 8
    --normalization RMSNorm
    --position-embedding-type rope
    --untie-embeddings-and-output-weights
)

TRAINING_ARGS=(
    --transformer-impl transformer_engine
    --use-mcore-models 
    --micro-batch-size 1
    --global-batch-size $GBS
    --train-iters 10
    --weight-decay 0.1 
    --adam-beta1 0.9 
    --adam-beta2 0.95 
    --init-method-std 0.006 
    --clip-grad 1.0 
    --bf16
    --disable-bias-linear
    --attention-dropout 0
    --hidden-dropout 0
    --swiglu
    --lr $LR #8.0e-5 
    --lr-decay-style cosine 
    --min-lr 8.0e-7
    --lr-warmup-iters $WARMUP #8000
    --ckpt-format torch
    --ddp-average-in-collective
    --overlap-grad-reduce
    --use-flash-attn
    --no-bias-swiglu-fusion
    --no-bias-dropout-fusion
    --no-gradient-accumulation-fusion

    # --recompute-granularity full # selective
    # --recompute-modules mlp
    # --recompute-method block # uniform # 
    # --recompute-num-layers 1

    # --use-optimizer-feature
    # --reuse-fp32-param

)

MODEL_PARALLEL_ARGS=(
    --tensor-model-parallel-size $TP
    --pipeline-model-parallel-size $PP
    --context-parallel-size $CP # 2
    --use-distributed-optimizer 
    --sequence-parallel
    # --decoder-first-pipeline-num-layers 7
    # --decoder-last-pipeline-num-layers 7
)

if [[ -z "${DATA_PATH}" || "${DATA_PATH}" == "MOCK" || -z "${TOKENIZER_MODEL_PATH}" || "${TOKENIZER_MODEL_PATH}" == "MOCK" ]]; then
    DATA_ARGS=(
        --mock-data
        --tokenizer-type NullTokenizer
        --vocab-size 128256
        --split 99,1,0
        --no-create-attention-mask-in-dataloader
    )
else
    DATA_ARGS=(
        --tokenizer-type HuggingFaceTokenizer
        --tokenizer-model ${TOKENIZER_MODEL_PATH}
        --data-path ${DATA_PATH}
        --split 949,50,1
    )
fi

EVAL_AND_LOGGING_ARGS=(
    --log-throughput
    --eval-iters 3
    --eval-interval 5
    --log-interval 1
    --timing-log-level 2
    --save-interval 1000 
    --eval-interval 1000 
    # --save $CHECKPOINT_PATH
    # --load $CHECKPOINT_PATH
    # --no-load-optim
    # --no-load-rng
    # --no-save-optim
    # --no-save-rng
    # --tensorboard-dir "${CHECKPOINT_PATH}/tensorboard" 
)

TORCH_PROFIE_ARGS=(
    --profile
    --profile-ranks 0 1 2 3 4 5 6 7
    --profile-step-start 3
    --profile-step-end 4
    --profile-dir torch_prof_llama_1nodes_tp4-pp8-cp1
    --use-pytorch-profiler
)

HIP_PROFIE_ARGS=(
    --profile
    --profile-ranks 0 1 2 3 4 5 6 7
    --profile-step-start 4
    --profile-step-end 5
    --use-hip-profiler
)

APP="python -u ${MEGATRON_PATH}/pretrain_gpt.py \
    ${GPT_MODEL_ARGS[@]} \
    ${TRAINING_ARGS[@]} \
    ${MODEL_PARALLEL_ARGS[@]} \
    ${DATA_ARGS[@]} \
    ${EVAL_AND_LOGGING_ARGS[@]} \
    ${DISTRIBUTED_ARGS[@]} \
    ${INITIALIZATION_ARGS[@]} \
    "

if [[ $profiling == "torch" ]]; then
    APP+=" ${TORCH_PROFIE_ARGS[@]}"
elif [[ $profiling == "hip" ]]; then
    mkdir -p hip_prof_data
    APP+=" ${HIP_PROFIE_ARGS[@]}"
    APP="hipprof -d hip_prof_data --hip-trace --trace-off ${APP}"
fi

#for hygon cpu
${launch_with_binding} ${LOCAL_RANK} ${APP}
