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
    elif [[ $para == --ckpt-mode* ]];then
        ckpt_mode=${para#*=}
    elif [[ $para == --parallel-mode* ]];then
        parallel_mode=${para#*=}
    elif [[ $para == --save-interval* ]];then
        save_interval=${para#*=}
    elif [[ $para == --train-iters* ]];then
        train_iters=${para#*=}
    elif [[ $para == --eval-iters* ]];then
        eval_iters=${para#*=}
    elif [[ $para == --eval-interval* ]];then
        eval_interval=${para#*=}
    elif [[ $para == --ckpt-format* ]];then
        ckpt_format=${para#*=}
    elif [[ $para == --use-dist-ckpt ]];then
        use_dist_ckpt=1
    elif [[ $para == --no-use-dist-ckpt ]];then
        use_dist_ckpt=0
    elif [[ $para == --num-distributed-optimizer-instances* ]];then
        hsdp_instances=${para#*=}
    elif [[ $para == --sp* ]];then
        sp=${para#*=}
    elif [[ $para == --zero* ]];then
        zero=${para#*=}
    elif [[ $para == --no-load-optim ]];then
        no_load_optim=1
    elif [[ $para == --no-load-rng ]];then
        no_load_rng=1
    elif [[ $para == --no-save-optim ]];then
        no_save_optim=1
    elif [[ $para == --no-save-rng ]];then
        no_save_rng=1
    elif [[ $para == --enable-gloo-process-groups ]];then
        enable_gloo_process_groups=1
    elif [[ $para == --disable-gloo-process-groups ]];then
        enable_gloo_process_groups=0
    elif [[ $para == --no-ckpt-fully-parallel-save ]];then
        ckpt_fully_parallel_save=0
    elif [[ $para == --ckpt-fully-parallel-save ]];then
        ckpt_fully_parallel_save=1
    elif [[ $para == --use-tp-pp-dp-mapping ]];then
        use_tp_pp_dp_mapping=1
    elif [[ $para == --tp* ]];then
        tp=${para#*=}
    elif [[ $para == --pp* ]];then
        pp=${para#*=}
    elif [[ $para == --cp* ]];then
        cp=${para#*=}
    elif [[ $para == --global-batch-size* ]];then
        global_batch_size=${para#*=}
    elif [[ $para == --distributed-timeout-minutes* ]];then
        distributed_timeout_minutes=${para#*=}
    elif [[ $para == --micro-batch-size* ]];then
        micro_batch_size=${para#*=}
    elif [[ $para == --seq-length* ]];then
        seq_length=${para#*=}
    elif [[ $para == --num-layers* ]];then
        num_layers=${para#*=}
    elif [[ $para == --hidden-size* ]];then
        hidden_size=${para#*=}
    elif [[ $para == --ffn-hidden-size* ]];then
        ffn_hidden_size=${para#*=}
    elif [[ $para == --num-attention-heads* ]];then
        num_attention_heads=${para#*=}
    elif [[ $para == --num-query-groups* ]];then
        num_query_groups=${para#*=}
    elif [[ $para == --max-position-embeddings* ]];then
        max_position_embeddings=${para#*=}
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
CKPT_MODE=${ckpt_mode:-none}
PARALLEL_MODE=${parallel_mode:-dp}
SAVE_INTERVAL=${save_interval:-1000}
no_load_optim=${no_load_optim:-0}
no_load_rng=${no_load_rng:-0}
no_save_optim=${no_save_optim:-0}
no_save_rng=${no_save_rng:-0}
enable_gloo_process_groups=${enable_gloo_process_groups:-0}
ckpt_fully_parallel_save=${ckpt_fully_parallel_save:-1}

# 运行环境参数
DIST_URL=${1}
DIST_PORT=${2}

export RANK=${OMPI_COMM_WORLD_RANK}
export LOCAL_RANK=${OMPI_COMM_WORLD_LOCAL_RANK}
export WORLD_SIZE=${OMPI_COMM_WORLD_SIZE}
export LOCAL_WORLD_SIZE=${OMPI_COMM_WORLD_LOCAL_SIZE}
export MASTER_ADDR=${DIST_URL}
export MASTER_PORT=${DIST_PORT}

CURRENT_DIR=$( cd "$( dirname "$0" )" && pwd )
MEGATRON_PATH=$( dirname $( dirname ${CURRENT_DIR}))
export PYTHONPATH=${MEGATRON_PATH}:$PYTHONPATH

echo "[TRAIN_ENTER] host=$(hostname) pid=$$ pwd=$(pwd) RANK=$RANK WORLD_SIZE=$WORLD_SIZE LOCAL_RANK=$LOCAL_RANK LOCAL_WORLD_SIZE=$LOCAL_WORLD_SIZE MASTER_ADDR=$MASTER_ADDR MASTER_PORT=$MASTER_PORT NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-} C10D_SOCKET_IFNAME=${C10D_SOCKET_IFNAME:-} OMPI_RANK=$OMPI_COMM_WORLD_RANK OMPI_LOCAL=$OMPI_COMM_WORLD_LOCAL_RANK" >&2

# default env
export GLOG_minloglevel=3
export CUDA_DEVICE_MAX_CONNECTIONS=1
export HSA_FORCE_FINE_GRAIN_PCIE=1
export OMP_NUM_THREADS=1
export GPU_MAX_HW_QUEUES=20
if [[ "${PARALLEL_MODE}" == "hsdp" ]]; then
    unset CUDA_DEVICE_MAX_CONNECTIONS
fi

#增加编译缓存
export cache_size_limit=64

TP=${tp:-8}
PP=${pp:-1}
CP=${cp:-1}
SP=${sp:-1}
ZERO=${zero:-1}
DP=$((${WORLD_SIZE} / ${TP} / ${CP} / ${PP}))
# GBS=$((144 * ${DP})) # 128*$DP
# LR=$(($GBS / 1152 * (0.00008))
# GBS=9216
# LR=6.40E-04
# GBS=4608
# LR=3.20E-04
# GBS=2304
# LR=1.60E-04
GBS=${global_batch_size:-512}
MICRO_BATCH_SIZE=${micro_batch_size:-1}
SEQ_LENGTH=${seq_length:-4096}
NUM_LAYERS=${num_layers:-80}
HIDDEN_SIZE=${hidden_size:-8192}
FFN_HIDDEN_SIZE=${ffn_hidden_size:-28672}
NUM_ATTENTION_HEADS=${num_attention_heads:-64}
NUM_QUERY_GROUPS=${num_query_groups:-8}
MAX_POSITION_EMBEDDINGS=${max_position_embeddings:-131072}
LR=1e-5
WARMUP=1 # $((8000 * 1152 / $GBS))
TRAIN_ITERS=${train_iters:-10}
EVAL_ITERS=${eval_iters:-3}
EVAL_INTERVAL=${eval_interval:-1000}
CKPT_FORMAT=${ckpt_format:-torch_dist}
if [[ "${PARALLEL_MODE}" == "hsdp" && -z "${ckpt_format:-}" ]]; then
    CKPT_FORMAT=fsdp_dtensor
fi
USE_DIST_CKPT=${use_dist_ckpt:-0}
if [[ "${CKPT_FORMAT}" == "torch" ]]; then
    USE_DIST_CKPT=${use_dist_ckpt:-1}
fi
DDP_AVERAGE_ARGS=()
if [[ "${PARALLEL_MODE}" != "hsdp" ]]; then
    DDP_AVERAGE_ARGS+=(--ddp-average-in-collective)
fi

ZERO_SHARDING_STRATEGY=no_shard
case "${ZERO}" in
    0)
        ZERO_SHARDING_STRATEGY=no_shard
        ;;
    1)
        ZERO_SHARDING_STRATEGY=optim
        ;;
    2)
        ZERO_SHARDING_STRATEGY=optim_grads
        ;;
    3)
        ZERO_SHARDING_STRATEGY=optim_grads_params
        ;;
    *)
        echo "Unsupported --zero=${ZERO}; expected 0, 1, 2, or 3" >&2
        exit 1
        ;;
esac

HSDP_ARGS=()
case "${PARALLEL_MODE}" in
    dp)
        ;;
    hsdp)
        HSDP_INSTANCES=${hsdp_instances:-}
        if [[ -z "${HSDP_INSTANCES}" ]]; then
            if [[ "${DP}" -gt 1 ]]; then
                HSDP_INSTANCES=$((DP / 2))
                if [[ "${HSDP_INSTANCES}" -lt 1 ]]; then
                    HSDP_INSTANCES=1
                fi
            else
                HSDP_INSTANCES=1
            fi
        fi
        HSDP_ARGS=(
            --use-megatron-fsdp
            --num-distributed-optimizer-instances ${HSDP_INSTANCES}
        )
        ;;
    *)
        echo "Unsupported --parallel-mode=${PARALLEL_MODE}; expected dp or hsdp" >&2
        exit 1
        ;;
esac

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
if [[ -n "${distributed_timeout_minutes:-}" ]]; then
    DISTRIBUTED_ARGS+=(--distributed-timeout-minutes ${distributed_timeout_minutes})
fi

GPT_MODEL_ARGS=(
    --seq-length ${SEQ_LENGTH} # 4096
    --num-layers ${NUM_LAYERS}
    --hidden-size ${HIDDEN_SIZE}
    --ffn-hidden-size ${FFN_HIDDEN_SIZE}
    --num-attention-heads ${NUM_ATTENTION_HEADS}
    --max-position-embeddings ${MAX_POSITION_EMBEDDINGS}
    --group-query-attention
    --num-query-groups ${NUM_QUERY_GROUPS}
    --normalization RMSNorm
    --position-embedding-type rope
    --untie-embeddings-and-output-weights
)

TRAINING_ARGS=(
    --transformer-impl transformer_engine
    --use-mcore-models
    --micro-batch-size ${MICRO_BATCH_SIZE}
    --global-batch-size $GBS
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
    --lr $LR #8.0e-5
    --lr-decay-style cosine
    --min-lr 8.0e-7
    --lr-warmup-iters $WARMUP #8000
    --ckpt-format ${CKPT_FORMAT}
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
    # --decoder-first-pipeline-num-layers 7
    # --decoder-last-pipeline-num-layers 7
)
if (( ZERO > 1 )); then
    MODEL_PARALLEL_ARGS+=(
        --use-distributed-optimizer
        --data-parallel-sharding-strategy ${ZERO_SHARDING_STRATEGY}
    )
fi
if [[ "${SP}" == "1" ]]; then
    MODEL_PARALLEL_ARGS+=(--sequence-parallel)
fi
if [[ "${use_tp_pp_dp_mapping:-0}" == "1" ]]; then
    MODEL_PARALLEL_ARGS+=(--use-tp-pp-dp-mapping)
fi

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
    --eval-iters ${EVAL_ITERS}
    --eval-interval ${EVAL_INTERVAL}
    --log-interval 1
    --timing-log-level 2
    --save-interval ${SAVE_INTERVAL}
    # --save $CHECKPOINT_PATH
    # --load $CHECKPOINT_PATH
    # --no-load-optim
    # --no-load-rng
    # --no-save-optim
    # --no-save-rng
    # --tensorboard-dir "${CHECKPOINT_PATH}/tensorboard"
)


CHECKPOINT_ARGS=()
case "${CKPT_MODE}" in
    none)
        ;;
    save)
        CHECKPOINT_ARGS+=(--save ${CHECKPOINT_PATH})
        ;;
    load)
        CHECKPOINT_ARGS+=(--load ${CHECKPOINT_PATH})
        ;;
    *)
        echo "Unsupported --ckpt-mode=${CKPT_MODE}; expected none, save, or load" >&2
        exit 1
        ;;
esac
if [[ "${ckpt_fully_parallel_save}" == "0" ]]; then
    CHECKPOINT_ARGS+=(--no-ckpt-fully-parallel-save)
fi
if [[ "${no_load_optim}" == "1" ]]; then
    CHECKPOINT_ARGS+=(--no-load-optim)
fi
if [[ "${no_load_rng}" == "1" ]]; then
    CHECKPOINT_ARGS+=(--no-load-rng)
fi
if [[ "${no_save_optim}" == "1" ]]; then
    CHECKPOINT_ARGS+=(--no-save-optim)
fi
if [[ "${no_save_rng}" == "1" ]]; then
    CHECKPOINT_ARGS+=(--no-save-rng)
fi
if [[ "${USE_DIST_CKPT}" == "1" ]]; then
    CHECKPOINT_ARGS+=(--use-dist-ckpt)
fi

GLOO_PROCESS_GROUP_ARGS=()
if [[ "${enable_gloo_process_groups}" != "1" ]]; then
    GLOO_PROCESS_GROUP_ARGS+=(--disable-gloo-process-groups)
fi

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
    ${DDP_AVERAGE_ARGS[@]} \
    ${MODEL_PARALLEL_ARGS[@]} \
    ${HSDP_ARGS[@]} \
    ${DATA_ARGS[@]} \
    ${EVAL_AND_LOGGING_ARGS[@]} \
    ${CHECKPOINT_ARGS[@]} \
    ${GLOO_PROCESS_GROUP_ARGS[@]} \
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
echo "[TRAIN_BEFORE_LAUNCH] host=$(hostname) rank=$RANK local_rank=$LOCAL_RANK launch=${launch_with_binding} trace=${LLAMA_LAUNCH_TRACE:-0}" >&2
echo "[TRAIN_APP] ${APP}" >&2
if [[ "${LLAMA_LAUNCH_TRACE:-0}" == "1" ]]; then
    bash -x ${launch_with_binding} ${LOCAL_RANK} ${APP}
    rc=$?
else
    ${launch_with_binding} ${LOCAL_RANK} ${APP}
    rc=$?
fi
echo "[TRAIN_EXIT] host=$(hostname) rank=$RANK local_rank=$LOCAL_RANK rc=$rc" >&2
exit $rc
