# <div align="center"><strong>FTCCL-das</strong></div>

[English](README.md) | [简体中文](README.zh-CN.md)

## 项目简介

FTCCL-das 基于中国科学院计算技术研究所的 [ExaFT](https://github.com/hpdss-group/ExaFT)，
面向海光 HCU 平台提供分布式训练容错能力。训练进程发生故障时，作业可以从检查点重启、
移除故障副本后继续训练，或在备用设备上恢复故障进程。

[CCL-D](https://github.com/hpdss-group/CCL-D) 负责检测和定位通信故障，ExaFT 负责恢复训练。
本仓库支持在 Slurm 或 OpenMPI 下运行 Megatron-LM，包含 HCU/RCCL 和 CUDA/NCCL 两套实现。

[环境要求](#环境要求) · [安装](#安装) · [接入现有训练任务](#接入现有训练任务) · [恢复验证](#恢复验证) · [上游信息](#上游信息) · [第三方声明](#第三方声明)

上游 FTCCL 已更名为 ExaFT。请从当前检出目录重新构建中间件，并将旧启动脚本中的 `FTCCL_*` 运行时变量迁移为 `EXAFT_*`。中间件库路径改为 `exaft_midware_hcu/build/libexaft_midware.so`，Python 补丁包名改为 `exaft_megatron_patch`。RCCL 构建选项 `FTCCL_HCU` 保持不变。

## 特性

- **三种恢复路径**——框架 checkpoint 重启、bypass（以缩小后的 world size
  继续）、migration（在备用设备上恢复故障 rank），共用同一套启动与验证流程。
- **透明集成**——原有调度分配、设备绑定和 Megatron 命令保持不变，在 worker
  边界通过环境设置启用。
- **成本感知自适应恢复（CAR）**——可选策略，依据目标负载的实测成本在
  checkpoint、bypass、migration 之间选择。
- **可扩展策略接口**——新的恢复策略可通过可行性 / 成本 / 计划接口接入。
- **DP 与 HSDP**——两种数据并行布局共用同一套启动与恢复实现。
- **HCU/RCCL 原生**——带扩展的 RCCL 后端加 HIP/RCCL 拦截中间件；同时包含
  CUDA/NCCL 实现。

本分支还包含[动态检查点](exaft_midware_hcu/experiments/dynamic_checkpoint/)、[热备](exaft_midware_hcu/experiments/warm_standby/)和 [32 节点 Cluster Manager 实验](exaft_midware_hcu/experiments/cm32/README.md)。CM32 的 Bridge、Core 版本和外部依赖请以实验说明为准。

## 仓库结构

```text
FTCCL-das/
├── custom-rccl-dtk-26.04/      带 ExaFT 扩展的 RCCL 后端
├── exaft_midware_hcu/
│   ├── src/                      HIP/RCCL 原生拦截层
│   ├── python/
│   │   ├── hcu_megatron/         HCU Megatron 兼容层
│   │   └── exaft_megatron_patch/  恢复与 CAR 运行时
│   ├── scripts/                  编译、启动、恢复与验证入口
│   ├── tests/                    运行时、协议和启动器测试
│   └── experiments/              恢复压力矩阵入口
├── datatest/                    测量与结果汇总脚本
├── exaft_lib/                   CUDA/NCCL 实现
├── exaft_midware/               CUDA/NCCL 中间层
├── env.sh                       HCU 仓库路径和 ExaFT 运行默认值
├── README.md
└── README.zh-CN.md
```

HCU 实现由 `custom-rccl-dtk-26.04/` 和 `exaft_midware_hcu/` 组成。
Megatron-LM 是外部依赖，不包含在本仓库中。Git 会忽略生成的 `build/`、
`runs/` 和结果目录。

## 环境要求

HCU 驱动、DTK/HIP 编译器、PyTorch、RCCL 和 MPI 需使用相互兼容的软件栈。
参考环境如下：

| 组件 | 参考配置 |
| --- | --- |
| DTK/HIP | DTK 26.04 |
| PyTorch | `2.9.0+das.opt1.dtk2604` HCU 版本 |
| Python | 3.10 及以上；参考版本为 3.11.9 |
| MPI | OpenMPI 5.0.3，包含开发头文件和 `mpicxx` |
| 编译工具 | CMake 3.18 及以上、Make、Git、C++17 编译器、`hipcc`、`rocm-cmake` |
| Megatron | 基于 Megatron Core 0.15.0 的外部 HCU 兼容版本 |

使用 ExaFT 前，先激活平台提供的 HCU/DTK、Python、MPI 和网络环境。
所有 worker 节点需使用相同的仓库、动态库和 Python 绝对路径。

## 安装

### 1. 获取 ExaFT 和 Megatron-LM

```bash
git clone https://github.com/HYGON-AI/FTCCL-das.git
cd FTCCL-das
export EXAFT_ROOT="$PWD"

# 实际运行时请使用与目标平台匹配的 HCU Megatron 版本。
git clone --branch core_v0.15.0 --depth 1 \
  https://github.com/NVIDIA/Megatron-LM.git Megatron-LM
export MEGATRON_HOME="$EXAFT_ROOT/Megatron-LM"
```

上游 tag 是源码基线。HCU 执行需要与所选 DTK/PyTorch 软件栈匹配的
Megatron 适配版本。

### 2. 安装 Python 依赖

```bash
python3 -m pip install \
  'numpy<2.0.0' 'packaging>=24.2' 'setuptools>=80.0.0' \
  pybind11 einops tqdm pyyaml psutil
python3 -m pip install --no-deps --no-build-isolation -e "$MEGATRON_HOME"
```

根据所选模型、tokenizer、checkpoint 后端或仓库测试安装可选依赖：

```bash
python3 -m pip install transformers sentencepiece tiktoken
python3 -m pip install 'tensorstore!=0.1.46,!=0.1.72'
python3 -m pip install pytest
```

### 3. 编译 RCCL 后端和中间层

设置平台路径和目标架构：

```bash
: "${ROCM_PATH:?请设置 DTK/ROCm 安装前缀}"
: "${HIP_PATH:?请设置 HIP 安装前缀}"
: "${GPU_TARGETS:?请设置目标 gfx 架构}"
command -v python3 hipcc mpicxx cmake
```

编译修改后的 RCCL 后端：

```bash
CXX="$(command -v hipcc)" CC="$(command -v hipcc)" cmake \
  -S custom-rccl-dtk-26.04 \
  -B custom-rccl-dtk-26.04/build \
  -DROCM_PATH="$ROCM_PATH" \
  -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
  -DFTCCL_HCU=ON \
  -DGPU_TARGETS="$GPU_TARGETS"

cmake --build custom-rccl-dtk-26.04/build -j "$(nproc)"
```

使用该后端编译 HCU 中间层：

```bash
CXX="$(command -v hipcc)" cmake \
  -S exaft_midware_hcu \
  -B exaft_midware_hcu/build \
  -DRCCL_ROOT="$EXAFT_ROOT/custom-rccl-dtk-26.04/build" \
  -DHIP_PATH="$HIP_PATH" \
  -DROCM_PATH="$ROCM_PATH"

cmake --build exaft_midware_hcu/build -j "$(nproc)"
```

运行所需的动态库为：

```text
custom-rccl-dtk-26.04/build/librccl.so
exaft_midware_hcu/build/libexaft_midware.so
```

### 4. 加载 ExaFT 环境

`env.sh` 为 `EXAFT_ROOT`、`MEGATRON_HOME`、`EXAFT_RCCL_HOME`、两个运行时
动态库以及集合通信参数设置仓库内默认值。所有路径都可在加载前覆盖。

```bash
export MEGATRON_HOME=/absolute/path/to/megatron
source env.sh

test -r "$EXAFT_RCCL_HOME/librccl.so"
test -r "$EXAFT_MIDWARE_LIBRARY"
```

`exaft_midware_hcu/python/` 下的 Python 兼容包通过 `PYTHONPATH` 加载，
不需要单独编译原生扩展。

## 接入现有训练任务

保留原有调度资源、设备绑定、网络配置、模型参数和 Megatron 命令，
在 worker 启动边界加入 ExaFT：

```bash
export EXAFT_ROOT=/absolute/path/to/FTCCL-das
export MEGATRON_HOME=/absolute/path/to/megatron
source "$EXAFT_ROOT/env.sh"
export EXAFT_ENABLE=1
source "$EXAFT_ROOT/exaft_midware_hcu/scripts/megatron_env.sh"

exec python3 "$MEGATRON_HOME/pretrain_gpt.py" "$@"
```

将上述片段放入 MPI 或调度器启动的 worker 脚本。辅助脚本会选择修改后的
RCCL 库、预加载 ExaFT middleware、加入 Python 适配层，并启用检测和恢复运行时。
配套的无 Python 恢复适配器运行可设置 `EXAFT_ENABLE=0`。

每个作业应使用独立的共享控制目录：

```bash
export EXAFT_BYPASS_DIR=/shared/path/to/this-job/exaft-control
```

## 恢复验证

Checkpoint、bypass 和 migration 的验证入口集中在
`exaft_midware_hcu/scripts/` 下：

| 恢复路径 | Demo | 端到端验证 |
| --- | --- | --- |
| 框架 Checkpoint | `run_megatron_hsdp_real_kill_demo.py --recovery-strategy checkpoint` | `run_megatron_hsdp_e2e.sh --mode real-kill --recovery-strategy checkpoint` |
| Bypass | `run_megatron_hsdp_real_kill_demo.py --recovery-strategy bypass` | `run_megatron_hsdp_e2e.sh --mode real-kill --recovery-strategy bypass` |
| Migration | `run_megatron_migration_demo.py` | `run_megatron_migration_e2e.sh` |

`run_megatron_hsdp_multinode.sh` 是三条路径共用的资源和环境启动器，
支持活动的 Slurm allocation 或显式 OpenMPI hostfile。

### 公共启动环境

在仓库根目录下执行验证，指定外部 Megatron 路径和唯一输出目录：

```bash
export MEGATRON_HOME=/absolute/path/to/megatron
source env.sh
export MEGATRON_SKIP_UNIFIED_MEMORY_BUILD=1
export EXAFT_TRANSFORMER_IMPL=local
export EXAFT_NORMALIZATION=RMSNorm
export EXAFT_NO_PERSIST_LAYER_NORM=1
export EXAFT_UNTIE_EMBEDDINGS_AND_OUTPUT_WEIGHTS=1
export EXAFT_GLOBAL_BATCH_SIZE=4
export EXAFT_RUN_ROOT=/shared/path/to/exaft-run
```

显式分配资源时，用已经分配给作业的节点生成 hostfile：

```bash
export EXAFT_HOSTFILE=/path/to/training.hosts
export EXAFT_MASTER_ADDR=<rank-0-host>
export EXAFT_MASTER_PORT=<free-port>
```

hostfile 中每个非注释行使用 OpenMPI 格式 `host slots=N`。使用 Slurm 时省略
`EXAFT_HOSTFILE`，启动器会从当前 allocation 中获取训练节点。

### Checkpoint 和 Bypass

对同一配置分别运行无故障对照和故障恢复。`--inner` 表示优化器分片组大小；
对于 `1111` 拓扑，`--inner 1` 为 DP，更大的值为 HSDP。

```bash
# 无故障对照
bash exaft_midware_hcu/scripts/run_megatron_hsdp_e2e.sh \
  --mode no-kill --topology 1111 --inner 2 \
  --recovery-strategy bypass

# Bypass 恢复
bash exaft_midware_hcu/scripts/run_megatron_hsdp_e2e.sh \
  --mode real-kill --topology 1111 --inner 2 \
  --recovery-strategy bypass

# 框架 Checkpoint 恢复
bash exaft_midware_hcu/scripts/run_megatron_hsdp_e2e.sh \
  --mode real-kill --topology 1111 --inner 2 \
  --recovery-strategy checkpoint
```

对照标记为 `EXAFT_HSDP_NO_KILL_PASS`，恢复成功标记为
`EXAFT_HSDP_REAL_KILL_PASS`。保留各 rank 日志，并确认恢复后已成功执行优化器步。

完整状态 checkpoint 测量需保存和恢复模型、优化器和 RNG 状态，并启用全并行
checkpoint 保存。保存和加载任务应使用相同的模型、并行配置、checkpoint 路径和优化器配置。

### Migration

Migration 需要位于训练资源之外的备用位置。使用显式 hostfile 时：

```bash
export EXAFT_SPARE_HOSTFILE=/path/to/spare.hosts
export EXAFT_MIGRATION_SPARE_DEVICE=0
export EXAFT_HSDP_INSTANCES=2
export EXAFT_MIGRATION_TRAIN_ITERS=12

bash exaft_midware_hcu/scripts/run_megatron_migration_e2e.sh \
  --failure-rank 3 --snapshot-iteration 3
```

E2E 入口会先运行对照，再运行故障用例。成功标记为：

```text
EXAFT_MIGRATION_E2E_PASS exact_state=1 exact_rank_local_losses=1
```

使用 Slurm allocation 时，migration 会将最后一个已分配节点作为备用节点。
显式分配时，`EXAFT_HOSTFILE` 和 `EXAFT_SPARE_HOSTFILE` 分别描述训练与备用资源。

### 直接使用共用启动器

同一 allocation 可直接复用于不同恢复路径：

```bash
bash exaft_midware_hcu/scripts/run_megatron_hsdp_multinode.sh \
  --recovery-strategy bypass --failure-events 1 --failure-replica random

bash exaft_midware_hcu/scripts/run_megatron_hsdp_multinode.sh \
  --recovery-strategy migrate --failure-rank 3
```

主要启动变量如下：

| 变量 | 作用 |
| --- | --- |
| `EXAFT_HOSTFILE` | 显式训练 hostfile |
| `EXAFT_SPARE_HOSTFILE` | 显式 migration 备用 hostfile |
| `EXAFT_RUN_ROOT` | 共享日志、同步文件和结果目录 |
| `EXAFT_MASTER_ADDR`, `EXAFT_MASTER_PORT` | rank 0 rendezvous 端点 |
| `EXAFT_HSDP_INSTANCES` | 优化器副本组数量 |
| `EXAFT_MIGRATION_SPARE_DEVICE` | 替代 rank 使用的设备 |

Python demo 入口可通过 `--help` 查看完整的模型、故障和节点放置参数。

## 成本感知自适应恢复

CAR 是可选的 middleware 策略，根据目标工作负载的实测数据，在 checkpoint 重启、
bypass 和 migration 之间选择：

```bash
bash exaft_midware_hcu/scripts/run_megatron_hsdp_multinode.sh \
  --recovery-strategy migrate \
  --car-profile /path/to/measured-car-profile.json
```

运行目录中的 `car.decision.json` 记录选择结果，`car.profile.json` 记录更新后的测量数据。

### 可扩展恢复策略

策略位于 `exaft_midware_hcu/python/exaft_megatron_patch/recovery_strategies/`，
checkpoint、bypass 和 migration 分别使用独立模块。每种策略实现
`is_feasible(context)`、`estimate_cost(context)` 和 `build_plan(context)`，
分别返回 `Feasibility`、`CostEstimate` 和 `RecoveryPlan`。
接口及 `register_strategy(name, strategy)` 注册入口定义在 `recovery_strategy.py`。
扩展策略在监督进程和 worker 启动时注册，先于成本模型构造和恢复流程执行。

CAR 遍历注册策略，筛选可行候选，以秒为单位比较故障发生至训练完成的预计成本，
仅调用选中策略构建计划。只有一个可行策略时无需成本 profile；成本相同时按注册顺序选择。
ERC 根据计划中的参与者、重启/替代进程操作、拓扑及状态来源统一协调恢复。
扩展策略可复用这些操作而无需修改 CAR；策略专属测量适配器为可选项。
新的状态格式或执行操作通过对应的框架、通信适配器接入。

## 通信与回归检查

不依赖 Megatron 运行集合通信检查：

```bash
bash exaft_midware_hcu/scripts/run_smoke.sh \
  --hostfile "$EXAFT_HOSTFILE" \
  --build-dir "$EXAFT_ROOT/exaft_midware_hcu/build" \
  --sync-dir "$EXAFT_RUN_ROOT/dp-smoke"

bash exaft_midware_hcu/scripts/run_hsdp_smoke.sh \
  --hostfile "$EXAFT_HOSTFILE" \
  --build-dir "$EXAFT_ROOT/exaft_midware_hcu/build" \
  --sync-dir "$EXAFT_RUN_ROOT/hsdp-smoke" \
  --bypass --failed-ranks 2,3 --replica-size 2
```

对应成功标记为 `EXAFT_MIDDLEWARE_HCU_SMOKE_PASS` 和
`EXAFT_HSDP_SMOKE_SUITE_PASS`。

仓库回归测试位于 `exaft_midware_hcu/tests/`：

```bash
source env.sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q exaft_midware_hcu/tests
```

## 复现论文实验

所有对比方法使用相同的模型、拓扑、batch、优化器、随机种子、allocation 和故障位置。
记录以下内容：

- ExaFT 和外部 Megatron 的 commit；
- HCU、DTK、PyTorch、RCCL 和 MPI 版本；
- 训练与备用 hostfile、并行拓扑和模型配置；
- 故障 rank 或 replica 以及注入时刻；
- 完整的各 rank 日志和故障后首个成功优化器步；
- 框架 checkpoint 恢复的文件大小和完整状态保存/加载时间；
- 使用相同恢复完成边界统计各系统的 `Detect + Rebuild` 和端到端
  `Recovery time`。

“恢复验证”一节提供 checkpoint、bypass 和 migration 的统一入口。论文规模实验
使用论文报告的模型配置替换小型验证参数，保留相同的启动器和验收证据。

## HCU 构建与兼容性

上面的 RCCL 构建命令开启 HCU 诊断信息。其他平台应省略 `-DFTCCL_HCU=ON`。
使用 RCCL 的安装脚本、独立工具或插件时，在构建前设置 `export FTCCL_HCU=ON`。
安装脚本支持 `--gpu_targets` 和原选项。HSL 仅用于显示，原有 RCCL 拓扑和环境变量的取值保持不变。

- 新入口为 `exaft_midware_hcu/` 和 `hcu_megatron`。在新的 Linux 检出目录中，可按下方步骤为旧启动器添加本地兼容链接。不要覆盖已有目录。
- 设备顺序、融合内核开关和测试开关优先使用 `EXAFT_HCU_VISIBLE_DEVICES_ORDER`、`EXAFT_HCU_DISABLE_CUDA_FUSED_KERNELS` 和 `EXAFT_TEST_HCU`，也可读取上述变量在 ExaFT 上游的原名。下方链接只兼容目录和导入路径，旧版 FTCCL 变量及库名需单独迁移。冒烟测试统一输出上文列出的 HCU 标记，请同步更新旧解析器。
- Slurm 资源名以集群实际配置为准。热备和动态检查点第七阶段通过 `FT_GRES_TYPE` 设置资源类型及型号前缀，CM32 使用含数量的 `FT_GRES`。

```bash
ln -sT exaft_midware_hcu exaft_midware_dcu
ln -sT hcu_megatron exaft_midware_hcu/python/dcu_megatron
```

## 上游信息

本仓库采用以下固定上游基线。

- **上游项目**：ExaFT
- **上游仓库**：[https://github.com/hpdss-group/ExaFT.git](https://github.com/hpdss-group/ExaFT)
- **上游分支**：[`main`](https://github.com/hpdss-group/ExaFT/tree/main)
- **上游标签**：无，按提交号固定版本
- **上游提交**：[`79162aa4a3ff45fefdb04353d914ba6e1e5b77c5`](https://github.com/hpdss-group/ExaFT/commit/79162aa4a3ff45fefdb04353d914ba6e1e5b77c5)
- **上游许可证**：[BSD-3-Clause](https://github.com/hpdss-group/ExaFT/blob/79162aa4a3ff45fefdb04353d914ba6e1e5b77c5/LICENSE)

**Modified by Hygon Information Technology Co., Ltd.** 海光的修改包括 HCU 中间件入口、
训练与恢复脚本、RCCL 诊断输出和构建配置。仓库保留上游版权声明与许可条款。

## License

ExaFT 及海光对 ExaFT 的修改采用 [BSD-3-Clause](./LICENSE) 许可证。第三方组件遵循各自的许可条款。

## 第三方声明

仓库包含修改后的 [RCCL](./custom-rccl-dtk-26.04/LICENSE.txt) 和 [NCCL](./exaft_lib/LICENSE.txt)
源码。Megatron-LM、Megatron Bridge 和 Cluster Manager 需单独获取。
组件来源、许可证和版权声明见 [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)。
