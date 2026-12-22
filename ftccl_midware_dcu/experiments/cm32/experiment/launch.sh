#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
# Called through the existing outer Slurm. No change to its allocation or node state.
set -euo pipefail
export NK_KIT=$(cd "$(dirname "$0")" && pwd)
source "$NK_KIT/paths.sh"
study=${FT_RUN:?use start.sh}
[[ -z ${SLURM_CONF:-} && -z ${SLURM_JOB_ID:-} && -d "$FT_HOME/stack/cm" && -x "$NK_KIT/blas_trace.so" ]]
[[ $1 == healthy || ${FT_INJECT:-} == yes ]] || exit 2
mapfile -t group < <(cut -f1 "$study/placement.tsv")
mapfile -t parents < <(cut -f2 "$study/placement.tsv")
required=33
if [[ $1 == healthy ]]; then required=32; fi
[[ ${#group[@]} == "$required" && ${#parents[@]} == "$required" ]]
export NK_OUTER=${parents[0]} NK_CTL_JOB=${parents[0]} NK_A=${group[0]} NK_B=${group[31]} NK_C=${group[32]:-unassigned} NK_CTL=${group[0]}
export NK_TRAIN=$(IFS=,; echo "${group[*]:0:32}")
export WS_CASE=$1 WS_ACCUM=${3:?false or true}
[[ $WS_ACCUM == false || $WS_ACCUM == true ]]
case "$1-$2-$3" in
    warm-1-false|cold-2-false|healthy-3-false|warm-4-true|cold-5-true|healthy-6-true) ;;
    *) exit 2 ;;
esac
export NK_ROOT="$study/$WS_CASE-$2" NK_CLUSTER="ftcm${FT_SCOPE}$WS_CASE$2"
# Keep the remaining cases below the ephemeral range. Preserve completed case ports.
port_base=31800
if (( $2 >= 3 )); then port_base=26000; fi
export NK_PORT=$((port_base+420*$2)) NK_FIRST=$((971001+100*$2))
export PYTHONDONTWRITEBYTECODE=1
cd "$study"
mkdir -m 700 "$NK_ROOT"
cd "$NK_ROOT"
export NK_CHECKPOINT="$FT_DATA/ckpt-$WS_CASE-$2"
export NK_TRACE="$FT_DATA/trace-$WS_CASE-$2"
cp "$study/placement.tsv" .
declare -A allocations
for i in "${!group[@]}"; do
    job=${parents[i]}
    [[ "$job" =~ ^[0-9]+$ && ${group[i]} =~ ^[a-zA-Z0-9-]+$ ]]
    allocations[$job]="${allocations[$job]:-}${group[i]},"
done
declare -A gres
for job in "${!allocations[@]}"; do
    jobinfo=$(scontrol show job -o "$job")
    [[ " $jobinfo " == *" UserId=$(id -un)("* && " $jobinfo " == *" JobState=RUNNING "* && " $jobinfo " == *" Partition=$FT_PARTITION "* ]]
    printf '%s\n' "$jobinfo" >> outer.before
    gres[$job]=$FT_GRES
    if [[ "$FT_GRES" == dcu:Hygon:8 && " $jobinfo " == *" TresPerNode=gres/dcu:8 "* ]]; then gres[$job]=dcu:8; fi
    printf '%s\n' "${allocations[$job]%,}" | tr ',' '\n' > "hosts.$job"
done
printf "%s %s %s %s\n" "$WS_CASE" "$2" "$WS_ACCUM" "$NK_C" > invocation.txt
touch stop restore armed abort slurm.conf gres.conf cgroup.conf plugstack.conf fenced.json
printf '%s\n' "${group[@]}" > allowed.hosts
printf '%s\n' "$NK_CTL" "$NK_C" > reserve.hosts
for h in "${group[@]}";do : > "$h.json"; : > "released-$h.json"; done
inventory_ready() {
    for h in "${group[@]}";do [[ -s "$h.json" ]] || return 1;done
}
driver=(srun --export=ALL --jobid="$NK_CTL_JOB" --exact --immediate=18 -N1 -n1 -c3 --mem=4G --mpi=none --cpu-bind=none --input=none --gres=none -w "$NK_CTL")

git -C "$FT_HOME" rev-parse HEAD > source-commit.txt
(cd "$FT_HOME" && sha256sum config.sh cm_ftccl/*.py experiment/*.{sh,py} patches/*.patch experiment/blas_trace.so "$WS_MIDDLEWARE") > sources.sha256
cp "$WS_MODEL/config.json" deepseek-config.json
cp "$FT_HOME/config.sh" config-used.sh
mkdir -m 700 .auth
(umask 077;dd if=/dev/urandom of=.auth/munge.key bs=256 count=1 status=none)
workers=()
finish() {
    date -Ins > stop
    for pid in "${workers[@]}"; do wait "$pid" || echo "check outer worker $pid"; done
    unlink .auth/munge.key
    rmdir .auth
    for job in "${!allocations[@]}"; do scontrol show job -o "$job" >> outer.after || true; done
    date -Ins > workers.exited
    if [[ -d "$NK_CHECKPOINT" ]]; then
        "${driver[@]}" python3 -Bu "$FT_HOME/cleanup.py" "${NK_ROOT##*/}" > cleanup-data.log 2>&1 || { tail -15 cleanup-data.log; exit 35; }
    fi
    date -Ins
}
trap finish EXIT
trap 'exit 143' TERM INT
echo "$(date -Ins) $NK_ROOT $WS_CASE"
for job in "${!allocations[@]}"; do
    hosts=${allocations[$job]%,}
    IFS=, read -ra subset <<< "$hosts"
    NK_OUTER="$job" srun --export=ALL --jobid="$job" --job-name="cm32-$WS_CASE-$2" --exact --immediate=45 \
        -N"${#subset[@]}" -n"${#subset[@]}" --ntasks-per-node=1 -c120 --mem=400G \
        --mpi=none --cpu-bind=none --input=none -w "$hosts" --gres="${gres[$job]}" \
        --kill-on-bad-exit=1 -l python3 -Bu "$NK_KIT/cluster.py" node > "outer-workers.$job.log" 2>&1 &
    workers+=("$!")
done
for i in {1..900}; do
    for pid in "${workers[@]}"; do kill -0 "$pid" 2>/dev/null || { tail -n 16 outer-workers.*.log; exit 23; };done
    if inventory_ready; then break; fi
    sleep 1
done
inventory_ready
[[ $(df -Pk "$(dirname "$NK_CHECKPOINT")"|awk 'END {print $4}') -gt 387973120 ]]
mkdir -m 2770 "$NK_TRACE"
mkdir -m 2770 "$NK_CHECKPOINT"
stat -c '%d %i %u' "$NK_CHECKPOINT" > checkpoint.identity
"${driver[@]}" python3 -Bu "$NK_KIT/cluster.py" controller 2>&1|tee outer-controller.log
