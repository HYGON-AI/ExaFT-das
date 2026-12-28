#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

set -euo pipefail
usage() {
    cat <<'EOF'
bash start.sh healthy JOBID [JOBID ...]           32 台，无故障
bash start.sh warm --inject JOBID [JOBID ...]     32 台训练和 1 台热备
bash start.sh cold --inject JOBID [JOBID ...]     32 台训练和 1 台冷备
bash start.sh matrix --inject JOBID [JOBID ...]   两套规约配置，每套 Warm、Cold、Healthy
--inject 仅在本次私有 Slurm 中模拟训练节点下线。仅传入授权使用的空闲作业。
EOF
}
case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    healthy) export FT_INJECT=no FT_MODE=healthy; shift ;;
    warm|cold|matrix) [[ ${2:-} == --inject ]] || { usage >&2; exit 2; }
        export FT_INJECT=yes FT_MODE=$1; shift 2 ;;
    *) usage >&2; exit 2 ;;
esac
(( $# > 0 )) || { usage >&2; exit 2; }
for job in "$@"; do [[ $job =~ ^[1-9][0-9]*$ ]] || { usage >&2; exit 2; }; done
[[ -z ${SLURM_JOB_ID:-} && -z ${SLURM_STEP_ID:-} && -z ${SLURM_CONF:-} ]] ||
    { echo '请从外层登录会话运行，不要在现有 Step 或私有 Slurm 环境中运行。' >&2; exit 2; }
unset PYTHONOPTIMIZE PYTHONPATH LD_PRELOAD
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
umask 027
source "$(dirname "$0")/config.sh"
[[ ${FT_GRES:-} =~ ^[[:alnum:]_.-]+(:[[:alnum:]_.-]+)?:8$ ]] ||
    { echo 'Set FT_GRES to the Slurm resource name, optional model and count of 8 per node' >&2; exit 2; }
export FT_GRES
source "$FT_HOME/experiment/paths.sh"
[[ $FT_ACCUM == true || $FT_ACCUM == false ]] || exit 2
[[ $WS_IMAGE =~ ^[0-9a-f]{64}$ ]] || exit 2
for path in "$FT_HOME" "$FT_RESULTS" "$FT_STORAGE" "$FT_HYHAL"; do
    [[ $path =~ ^/[a-zA-Z0-9_./+-]+$ ]] || { echo "请使用无空格的共享绝对路径 $path" >&2; exit 2; }
done
for cmd in python3 sinfo squeue scontrol srun; do
    command -v "$cmd" >/dev/null || { echo "缺少外层命令 $cmd" >&2; exit 2; }
done
name=${RUN_ID:-$(date +%Y%m%d-%H%M%S)-$$}
[[ $name =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$ ]] || { echo 'RUN_ID 无效' >&2; exit 2; }
mkdir -p -- "$FT_RESULTS/$name" "$FT_STORAGE/$name"
FT_RUN=$(cd "$FT_RESULTS/$name" && pwd -P)
FT_DATA=$(cd "$FT_STORAGE/$name" && pwd -P)
FT_SCOPE=$(printf '%s' "$FT_RUN" | sha256sum | cut -c1-10)
export FT_RUN FT_DATA FT_SCOPE
cd "$FT_RUN"
echo "结果目录 $FT_RUN"
echo "数据目录 $FT_DATA"
exec python3 -Bu "$FT_HOME/matrix.py" "$@"
