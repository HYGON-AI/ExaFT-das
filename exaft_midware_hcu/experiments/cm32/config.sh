#!/usr/bin/env bash
# 将源码和依赖放在所有计算节点同路径可见、允许执行的共享盘。
# 默认所有路径相对本文件解析。需要时只改下面这两处输出位置。
export FT_HOME="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export FT_RESULTS="${FT_RESULTS:-$FT_HOME/runs}"
export FT_STORAGE="${FT_STORAGE:-$FT_HOME/data}"

# 主机必须有 8 张 HCU 和 4 个活动的 SHCA 端口。
export FT_PARTITION="${FT_PARTITION:-rg_temp}"
# Set FT_GRES in the launch environment. Offline checks do not request resources.
export FT_NET_IF="${FT_NET_IF:-eno1}"
export FT_HYHAL="${FT_HYHAL:-/opt/hyhal}"
export FT_DEVICE_GID="${FT_DEVICE_GID:-39}"
# 单组的 reduce_scatter_with_fp32_accumulation。matrix 会依次跑 false 和 true。
export FT_ACCUM="${FT_ACCUM:-true}"
# 计算节点上预置的本地训练镜像 ID，填 64 位十六进制值。
export WS_IMAGE="${WS_IMAGE:-}"
