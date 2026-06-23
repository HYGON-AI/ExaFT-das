
if [[ -f /public/software/apps/anaconda3/2023.09/etc/profile.d/conda.sh ]]; then
  source /public/software/apps/anaconda3/2023.09/etc/profile.d/conda.sh
  conda activate "${FTCCL_CONDA_ENV:-ftccl}"
  export PATH="${CONDA_PREFIX}/bin:${PATH}"
fi
export PYTHONNOUSERSITE=1
unset PYTHONPATH
hash -r
if command -v module >/dev/null 2>&1; then
  module load compiler/cmake/3.24.1 || true
  module load compiler/dtk/26.04 || true
  module load mpi/hpcx/2.18.0/gcc-8.5.0/shca || true
  module load app/rccl/shca_rdma_plugins/v8 || true
fi


export FTCCl_ROOT="${FTCCl_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
export FTCCL_ROOT="${FTCCL_ROOT:-${FTCCl_ROOT}}"
export MEGATRON_HOME="${MEGATRON_HOME:-${FTCCl_ROOT}/Megatron-LM}"
export FTCCl_RCCL_HOME=${FTCCl_ROOT}/custom-rccl-dtk-26.04/build_lxc
export FTCCl_RCCL_INCLUDE=${FTCCl_RCCL_HOME}/include
export FTCCl_RCCL_LIB=${FTCCl_RCCL_HOME}
export LD_LIBRARY_PATH=${FTCCl_RCCL_LIB}:${LD_LIBRARY_PATH:-}

export FTCCL_FCCL_LIBRARY=${FTCCl_RCCL_HOME}/librccl.so
export FTCCL_MIDWARE_LIBRARY=${FTCCl_ROOT}/ftccl_midware_dcu/build_lxc_hip/libftccl_midware.so
export FTCCL_TEST_PYTHON="${FTCCL_TEST_PYTHON:-${PYTHON:-python3}}"

export PYTHONWARNINGS=ignore
export GLOG_minloglevel=3
export CUDA_DEVICE_MAX_CONNECTIONS=1
export HSA_FORCE_FINE_GRAIN_PCIE=1
export OMP_NUM_THREADS=1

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
