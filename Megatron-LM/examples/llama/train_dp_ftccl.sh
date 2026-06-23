#!/bin/bash
set -euo pipefail

INITIALIZATION_ARGS=(--num-workers 2)
EXTRA_ARGS=()

for para in "$@"; do
    case "$para" in
        --data_path=*) data_path=${para#*=} ;;
        --tokenizer_path=*) tokenizer_path=${para#*=} ;;
        --checkpoint_path=*) checkpoint_path=${para#*=} ;;
        --launch_with_binding=*) launch_with_binding=${para#*=} ;;
        --train-iters=*) train_iters=${para#*=} ;;
        --global-batch-size=*) global_batch_size=${para#*=} ;;
        --micro-batch-size=*) micro_batch_size=${para#*=} ;;
        --seq-length=*) seq_length=${para#*=} ;;
        --num-layers=*) num_layers=${para#*=} ;;
        --hidden-size=*) hidden_size=${para#*=} ;;
        --ffn-hidden-size=*) ffn_hidden_size=${para#*=} ;;
        --num-attention-heads=*) num_attention_heads=${para#*=} ;;
        --profiling=*) profiling=${para#*=} ;;
        --reproduce)
            INITIALIZATION_ARGS=(--reproduce --num-workers 0)
            export MIOPEN_DEBUG_CONVOLUTION_DETERMINISTIC=1
            export ROCBLAS_ATOMICS_MOD=0
            export MIOPEN_DEBUG_CONV_FFT=0
            export MIOPEN_DEBUG_CONV_DIRECT=0
            export MIOPEN_DEBUG_CONV_GEMM=1
            export MIOPEN_DEBUG_CONV_WINOGRAD=0
            export MIOPEN_DEBUG_CONV_IMPLICIT_GEMM=0
            ;;
    esac
done

DIST_URL=${1:?missing master host}
DIST_PORT=${2:?missing master port}
RANK=${OMPI_COMM_WORLD_RANK:-${PMI_RANK:-${RANK:-0}}}
LOCAL_RANK=${OMPI_COMM_WORLD_LOCAL_RANK:-${LOCAL_RANK:-0}}
WORLD_SIZE=${OMPI_COMM_WORLD_SIZE:-${PMI_SIZE:-${WORLD_SIZE:-1}}}

CURRENT_DIR=$(cd "$(dirname "$0")" && pwd)
MEGATRON_PATH=$(dirname "$(dirname "${CURRENT_DIR}")")

DATA_PATH=${data_path:-/public/home/scnethpc26107/sdr/requirements/wikitext_llama3_text_document}
TOKENIZER_MODEL_PATH=${tokenizer_path:-/public/home/scnethpc26107/sdr/requirements/llama3.1-8B}
CHECKPOINT_PATH=${checkpoint_path:-./ckpt_dp_ftccl}
launch_with_binding=${launch_with_binding:-${CURRENT_DIR}/launch_with_binding.sh}
profiling=${profiling:-none}

export PYTHONPATH=${MEGATRON_PATH}:${PYTHONPATH:-}
export GLOG_minloglevel=3
export CUDA_DEVICE_MAX_CONNECTIONS=1
export HSA_FORCE_FINE_GRAIN_PCIE=1
export OMP_NUM_THREADS=1
export GPU_MAX_HW_QUEUES=20
export TORCHDYNAMO_DISABLE=1
export LD_LIBRARY_PATH=/public/home/scnethpc26107/.conda/envs/ftccl/lib:/public/software/compiler/dtk-26.04/dcc/gcvm/lib:${LD_LIBRARY_PATH:-}

TP=1
PP=1
CP=1
DP=$((WORLD_SIZE / TP / CP / PP))
GBS=${global_batch_size:-128}
MBS=${micro_batch_size:-1}
TRAIN_ITERS=${train_iters:-5}
LR=8E-05
WARMUP=1

DISTRIBUTED_ARGS=(
    --rank ${RANK}
    --world-size ${WORLD_SIZE}
    --local-rank ${LOCAL_RANK}
    --dist-url tcp://${DIST_URL}:${DIST_PORT}
)

GPT_MODEL_ARGS=(
    --seq-length ${seq_length:-2048}
    --num-layers ${num_layers:-8}
    --hidden-size ${hidden_size:-1024}
    --ffn-hidden-size ${ffn_hidden_size:-4096}
    --num-attention-heads ${num_attention_heads:-8}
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
    --micro-batch-size ${MBS}
    --global-batch-size ${GBS}
    --train-iters ${TRAIN_ITERS}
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
    --lr ${LR}
    --lr-decay-style cosine
    --min-lr 8.0e-7
    --lr-warmup-iters ${WARMUP}
    --ckpt-format torch
    --ddp-average-in-collective
    --overlap-grad-reduce
    --use-flash-attn
    --no-bias-swiglu-fusion
    --no-bias-dropout-fusion
    --no-gradient-accumulation-fusion
)

MODEL_PARALLEL_ARGS=(
    --tensor-model-parallel-size ${TP}
    --pipeline-model-parallel-size ${PP}
    --context-parallel-size ${CP}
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
    --log-interval 1
    --timing-log-level 2
    --save-interval 1000
    --eval-interval 1000
)

APP="python -u ${MEGATRON_PATH}/pretrain_gpt.py \
    ${GPT_MODEL_ARGS[@]} \
    ${TRAINING_ARGS[@]} \
    ${MODEL_PARALLEL_ARGS[@]} \
    ${DATA_ARGS[@]} \
    ${EVAL_AND_LOGGING_ARGS[@]} \
    ${DISTRIBUTED_ARGS[@]} \
    ${INITIALIZATION_ARGS[@]} \
    ${EXTRA_ARGS[@]} \
    "

if [[ "${profiling}" == "hip" ]]; then
    mkdir -p hip_prof_data
    APP="hipprof -d hip_prof_data --hip-trace --trace-off ${APP}"
fi

if [[ "${RANK}" == "0" ]]; then
    echo "DP_FTCCL_START world_size=${WORLD_SIZE} dp=${DP} tp=${TP} pp=${PP} cp=${CP} train_iters=${TRAIN_ITERS}"
fi

"${launch_with_binding}" "${LOCAL_RANK}" ${APP}
