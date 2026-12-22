#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
# Offline only. No cluster access, job allocation, container launch or compilation.
set -euo pipefail
unset LD_PRELOAD PYTHONPATH PYTHONOPTIMIZE FT_RUN FT_DATA
source "$(dirname "$0")/config.sh"
cd "$FT_HOME"
source experiment/paths.sh
for file in ./*.sh experiment/*.sh; do bash -n "$file"; done
for f in "$WS_MIDDLEWARE" "$NK_INSTALL"/bin/{srun,sbatch,sinfo,scontrol,squeue,salloc,scancel} \
    "$NK_INSTALL"/sbin/{slurmctld,slurmd,slurmstepd} "$NK_MUNGE/sbin/munged" \
    "$FT_HOME"/experiment/{prepare_node.sh,observe.py,blas_trace.so,batch.sh} \
    "$WS_MIDWARE"/experiments/warm_standby/{prepare_node.sh,observe.py}; do
    [[ -x "$f" ]] || { echo "缺少可执行文件 $f" >&2; exit 1; }
done
helper="$WS_CORE/megatron/core/datasets/helpers_cpp.cpython-312-x86_64-linux-gnu.so"
[[ -f "$helper" && ! "$WS_CORE/megatron/core/datasets/helpers.cpp" -nt "$helper" ]] ||
    { echo '请在训练环境中准备与 Core 源码匹配的 CPython 3.12 数据集扩展。' >&2; exit 1; }
export NK_ROOT="$FT_HOME"
source ./env.sh
python3 -B tests/entry.py
python3 -B tests/test_committed_prefix.py
python3 -B tests/test_portable.py
echo '离线校验通过。未启动 Slurm、Docker 或训练。'
