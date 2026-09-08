# FTCCL

[English](README.md) | [简体中文](README.zh-CN.md)

FTCCL 是面向分布式训练的容错集合通信框架。本仓库包含 DCU/RCCL 实现及其与 Megatron-LM 的集成。

DCU 版本提供两条恢复路径：**Bypass（旁路）**移除受故障影响的副本，由幸存 worker 继续训练；**Migration（迁移）**在备用设备上恢复故障 rank，保持 world size 和幸存 worker 进程不变。DP 与 HSDP 共用训练启动脚本。

## 仓库结构

```text
custom-rccl-dtk-26.04/  包含 FTCCL 扩展的 RCCL 实现
ftccl_midware_dcu/      DCU 中间件、恢复运行时、启动脚本和测试
Megatron-LM/            本项目使用的 Megatron-LM
jobs/                   面向特定集群的实验封装脚本
datatest/               通信与恢复基准测试
env.sh                  运行环境配置
```

`ftccl_lib/` 和 `ftccl_midware/` 是 CUDA/NCCL 版本，不用于下文的 DCU 工作流。

## 安装与接入

按本节顺序完成环境准备、Python 依赖安装、动态库编译、Python 适配层加载，最后在原训练 worker 中启用 FTCCL。安装过程不要求运行训练 demo。

### 1. 准备平台环境与仓库

使用 Linux，并准备与硬件匹配的 DCU 驱动、DTK/HIP 工具链和平台提供的 DCU PyTorch。执行下方命令前先安装并激活该环境；普通 CUDA 或 CPU PyTorch wheel 不能替代 DCU 版本。

| 组件 | 要求 / 参考版本 |
| --- | --- |
| DTK/HIP | 仓库 RCCL 分支面向 DTK 26.04；驱动、编译器和 PyTorch HIP 二进制需与平台匹配。 |
| PyTorch | 参考包版本为 `2.9.0+das.opt1.dtk2604`，是 DCU 构建，不是通用 PyPI `torch==2.9.0` wheel。 |
| Python | 仓库要求至少 3.10；参考环境为 3.11.9。编译 C++ 扩展还需要 Python 开发头文件。 |
| MPI | OpenMPI 及其开发头文件、`mpicxx`；参考环境为 OpenMPI 5.0.3。编译和启动应使用同一套 MPI。 |
| 构建工具 | CMake >= 3.18、Make、Git、C++17 编译器和 `hipcc`。RCCL 还需要 `rocm-cmake`，可通过平台/CMake 搜索路径提供，或允许构建过程下载该依赖。 |
| Megatron | 使用本仓库的 `Megatron-LM/`，其 Core 版本为 0.15.0；不要替换成无关的 PyPI 包或上游 checkout。 |

参考版本用于标识一套现有软件环境，不代表任意设备、驱动和并行拓扑的兼容保证。DCU 二进制包应从平台提供方获取，这里不假设存在通用的公开 wheel 下载地址。

克隆仓库、切换到 DCU 分支，并保留绝对路径：

```bash
git clone https://gitee.com/niheartent/ftccl.git
cd ftccl
git switch lxc-dcu
export FTCCL_ROOT="$PWD"
export MEGATRON_HOME="$FTCCL_ROOT/Megatron-LM"
export MEGATRON_SKIP_UNIFIED_MEMORY_BUILD=1
```

仓库中的 `env.sh` 是站点配置示例，不是通用环境安装器。使用配套 demo/E2E 时，需先按实际平台调整其中的模块、动态库和网卡配置，再加载；这些脚本会重复加载它。接入已有训练任务时，可沿用原本可用的平台环境。安装阶段不要预加载 FTCCL 动态库。

将 `ROCM_PATH` 设置为 DTK/ROCm 安装前缀，`HIP_PATH` 设置为 HIP 安装前缀，并将相应编译器、动态库和 MPI 加入环境搜索路径。根据平台工具报告的架构设置 `GPU_TARGETS`，例如实际的 `gfx...` 标识；多个目标用分号分隔。不要假设源码默认的 `gfx936` 就是当前设备架构。

```bash
: "${ROCM_PATH:?Set the DTK/ROCm installation prefix}"
: "${HIP_PATH:?Set the HIP installation prefix}"
: "${GPU_TARGETS:?Set the target gfx architecture(s)}"
command -v python3 hipcc mpicxx cmake
python3 --version
hipcc --version
mpirun --version
```

跨节点时，仓库、动态库和 Python 环境需位于相同绝对路径，同步目录和运行目录应共享且可写。启动前配置 worker SSH 访问、rank 0 rendezvous 地址、主机名解析和空闲端口。显式 hostfile 描述已有资源分配，共用启动器也可读取有效 Slurm 分配；如需提交作业，可使用后文单独介绍的 Slurm checkpoint 封装。

### 2. 安装 Python 依赖

在已激活的 DCU Python 环境中安装基础训练/构建依赖及本仓库的 Megatron Core。`--no-deps` 用于防止安装 Megatron 时替换平台提供的 PyTorch。`pip`、`pybind11` 和编译时使用的 Python 3 必须属于同一环境。

```bash
python3 -m pip install \
  'numpy<2.0.0' 'packaging>=24.2' 'setuptools>=80.0.0' \
  pybind11 einops tqdm pyyaml psutil
python3 -m pip install --no-deps --no-build-isolation -e "$MEGATRON_HOME"
```

开发工具链可用时，editable 安装会构建 Megatron 的 C++ 数据集辅助扩展；它与 DCU 适配层不是同一个组件。Megatron 也可能在训练启动阶段编译数据集辅助扩展。不要直接将上游 `[dev]` 依赖集合整套装入 DCU 环境，其中包含 CUDA/NVIDIA 专用组件。

按所选工作流安装可选依赖：

```bash
python3 -m pip install transformers sentencepiece tiktoken
python3 -m pip install 'tensorstore!=0.1.46,!=0.1.72'
python3 -m pip install pytest
```

第一行用于真实数据/tokenizer 流程，第二行用于依赖 TensorStore 的 checkpoint 后端，第三行用于仓库测试。小型 `local` Transformer 示例使用模拟数据，不要求 Transformer Engine。Llama 70B/405B 脚本要求 Transformer Engine 和 FlashAttention，使用前应安装与 PyTorch/DTK 匹配的 DCU 构建。启用 PyTorch/Triton 编译路径时，同样需要平台兼容的 Triton；安装任意 CUDA wheel 不能解决平台兼容问题。

### 3. 编译 RCCL 后端与中间件

从仓库根目录按选定的设备架构编译 RCCL：

```bash
CXX="$(command -v hipcc)" CC="$(command -v hipcc)" cmake \
  -S custom-rccl-dtk-26.04 \
  -B custom-rccl-dtk-26.04/build_lxc \
  -DROCM_PATH="$ROCM_PATH" \
  -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
  -DGPU_TARGETS="$GPU_TARGETS"

cmake --build custom-rccl-dtk-26.04/build_lxc -j "$(nproc)"
```

编译前核对 CMake 配置输出中的目标架构。然后使用同一后端编译中间件和通信冒烟测试程序：

```bash
CXX=hipcc cmake \
  -S ftccl_midware_dcu \
  -B ftccl_midware_dcu/build_lxc_hip \
  -DRCCL_ROOT="$FTCCL_ROOT/custom-rccl-dtk-26.04/build_lxc" \
  -DHIP_PATH="$HIP_PATH" \
  -DROCM_PATH="$ROCM_PATH"

cmake --build ftccl_midware_dcu/build_lxc_hip -j "$(nproc)"
```

预期产物为 `custom-rccl-dtk-26.04/build_lxc/librccl.so` 和 `ftccl_midware_dcu/build_lxc_hip/libftccl_midware.so`。Bypass 需要这两个库，无故障对照也不例外。迁移使用原生 RCCL 通信器的中止与重建机制，不预加载 bypass 拦截库。

### 4. 加载 Python 适配层

`ftccl_midware_dcu/python/dcu_megatron/` 是仓库自带的 Python 兼容层，用于兼容旧 DCU Megatron 导入路径，不需要单独编译，也不需要执行 `pip install dcu_megatron`。它默认关闭旧 CUDA fused-kernel 构建，但不负责构建 Transformer Engine、FlashAttention 或其他可选扩展。`MEGATRON_SKIP_UNIFIED_MEMORY_BUILD=1` 则单独用于跳过 DCU 路径上的 Megatron CUDA unified-memory 扩展构建。

训练 Python 启动前，`ftccl_midware_dcu/python` 和 `Megatron-LM` 都应加入 `PYTHONPATH`；下一步的环境辅助脚本会完成该配置。Python 随后发现 `sitecustomize.py`，在启用时安装 `ftccl_megatron_patch`；训练入口中的 `dcu_megatron.megatron_adaptor` 则由仓库内兼容包提供。

启用恢复前，可以用下方命令检查包位置和 PyTorch HIP 构建；它不启动训练，也不创建分布式进程组：

```bash
FTCCL_ENABLE=0 \
PYTHONPATH="$FTCCL_ROOT/ftccl_midware_dcu/python:$MEGATRON_HOME${PYTHONPATH:+:${PYTHONPATH}}" \
python3 - <<'PY'
import importlib.util
import torch

assert torch.version.hip, "A DCU/HIP PyTorch build is required"
print("PyTorch:", torch.__version__, "HIP:", torch.version.hip)
for name in ("dcu_megatron", "ftccl_megatron_patch"):
    spec = importlib.util.find_spec(name)
    assert spec is not None, f"Missing package: {name}"
    print(name, spec.origin)
PY
```

包定位检查不等同于训练或恢复验收。输出的适配包路径应指向本仓库，而非其他安装目录。

### 5. 接入现有训练任务（`FTCCL_ENABLE=1`）

FTCCL 附加在原训练命令上，不负责选择 DCU 型号、分配设备或替换模型配置。保留已有可用的 DTK/PyTorch/Megatron 环境、调度器分配、网络配置和训练参数。后端库需要针对该环境编译；此 DCU 入口不会自动选择或验证 CUDA/NCCL 环境。

在作业环境中配置一次安装路径和动态库路径：

```bash
: "${FTCCL_ROOT:?Set the repository root from step 1}"
export MEGATRON_HOME="$FTCCL_ROOT/Megatron-LM"
export FTCCL_BACKEND_LIBRARY="$FTCCL_ROOT/custom-rccl-dtk-26.04/build_lxc/librccl.so"
export FTCCL_MIDWARE_LIBRARY="$FTCCL_ROOT/ftccl_midware_dcu/build_lxc_hip/libftccl_midware.so"
test -r "$FTCCL_BACKEND_LIBRARY"
test -r "$FTCCL_MIDWARE_LIBRARY"
export FTCCL_ENABLE=1
```

上述路径对应仓库编译布局，也可以替换为实际安装路径。在已有的 **worker 启动脚本**中，启动 Python 前加入：

```bash
source "$FTCCL_ROOT/ftccl_midware_dcu/scripts/megatron_env.sh"
exec python3 "$MEGATRON_HOME/pretrain_gpt.py" "$@"
```

也可以在 worker 中显式配置同样的加载方式：

```bash
export LD_LIBRARY_PATH="${FTCCL_BACKEND_LIBRARY%/*}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export LD_PRELOAD="$FTCCL_MIDWARE_LIBRARY${LD_PRELOAD:+:${LD_PRELOAD}}"
export PYTHONPATH="$FTCCL_ROOT/ftccl_midware_dcu/python:$MEGATRON_HOME${PYTHONPATH:+:${PYTHONPATH}}"
export FTCCL_DETECT_ENABLE=1
exec python3 "$MEGATRON_HOME/pretrain_gpt.py" "$@"
```

将前面的第一段 worker 代码保存为共享路径下的 `/path/to/ftccl-worker.sh`。保留原 MPI 选项和训练参数，通过 MPI 调用该脚本。下方尖括号内容为占位说明，需要替换：

```text
mpirun <original MPI options> bash /path/to/ftccl-worker.sh <original training arguments>
```

确保启动器将作业变量传递到远端 worker。`LD_PRELOAD` 应设置在 worker 内，而不是 MPI 监督进程中。已有的 `RANK`、`LOCAL_RANK`、`WORLD_SIZE` 优先，公共 Python 入口仅在缺失时从 OpenMPI 补充。Rendezvous 地址和端口仍由原启动器提供。MPI 的非零退出策略需允许幸存进程恢复；仓库 demo 已处理该配置。

`FTCCL_BACKEND_LIBRARY` 优先于兼容的旧变量 `FTCCL_FCCL_LIBRARY`。设置 `FTCCL_ENABLE=0` 会跳过 Python 适配器安装，并在 Python 训练开始前关闭 bypass 和 detector；它不会卸载已经预加载的库，也不控制无关的原生可执行程序。不设置公共开关时，旧 Python 调用方式保持原行为。

公共入口使用现有 DP/HSDP 共用恢复运行时，从 Megatron 读取并行配置。当前要求受支持的 Megatron-FSDP/distributed-optimizer 配置，并不意味着任意训练配置都可容错。显式设置 `FTCCL_RECOVERY_MODE=dp` 可保留旧 DP 适配器。修改后端要求的集合通信设置（`NCCL_ALGO=Ring`、`NCCL_PROTO=SIMPLE`、`NCCL_CCLD_ENABLE=1`）仍放在平台或作业配置中。加载辅助脚本不会重写模型、batch、设备可见性或网卡配置。

环境配置还需满足所选拓扑的 Megatron 要求，例如 FSDP 路径不接受 `CUDA_DEVICE_MAX_CONNECTIONS=1`。

每个作业应使用独立的 `FTCCL_BYPASS_DIR`；跨节点运行时必须是共享路径。默认 `/tmp/ftccl_bypass` 只适合单个本机任务。接入时不注入固定 world size、故障 rank 或恢复后 batch。迁移仍需下文的监督进程和备用设备计划，仅预加载动态库不会启动替代 rank。

## 脚本入口

下表中的脚本均位于 `ftccl_midware_dcu/scripts/`。Demo 用于运行小模型训练实验，E2E 用于验证经过共用启动链路的完整流程。启动脚本负责组织 worker 和检查结果，恢复逻辑本身由中间件和 Python 运行时实现。

| 脚本 | 作用与用法 |
| --- | --- |
| `run_megatron_hsdp_real_kill_demo.py` | Bypass demo：启动 Megatron worker，解析故障副本，发送真实 `SIGKILL`，检查幸存进程恢复并完成训练。使用 `--no-kill` 运行无故障对照。 |
| `run_megatron_hsdp_e2e.sh` | Bypass E2E 入口：通过 `--mode no-kill`、`real-kill` 或 `real-kill-3fail` 选择模式，使用 `--topology 1111 --inner N` 配置拓扑，再调用共用启动器。 |
| `run_megatron_hsdp_multinode.sh` | 两条恢复路径共用的资源与环境启动器。读取 Slurm 分配或 `FTCCL_HOSTFILE`；`--recovery-strategy migrate` 选择迁移并预留备用资源。其他参数传给对应 demo。 |
| `run_megatron_migration_demo.py` | 生成 rank 放置方案，启动监督进程，在快照提交后注入一次非 rank 0 故障。本机使用 `--spare-device`，跨节点使用 `--spare-hostfile`；增加 `--car-profile PATH` 后使用自适应恢复而非固定迁移。 |
| `run_megatron_migration_e2e.sh` | 先运行无故障对照，再用相同配置运行故障迁移；逐 rank 比较最终完整状态和每次迭代的本地 loss。 |
| `run_megatron_migration.py` | 迁移监督进程及 worker 入口，通常由 demo 调用。接收 `--fault-mode --plan PATH --run-dir PATH --master-addr HOST`，再通过 `--` 传入训练脚本及参数。协调快照、确认 worker 退出、启动替代进程并检查恢复，不负责注入 demo 故障。 |
| `run_smoke.sh` | DP all-reduce 冒烟测试。必须指定 `--hostfile`；`--bypass --dead-rank R` 验证移除单个 rank 的通信路径，不运行 Megatron。 |
| `run_hsdp_smoke.sh` | 多 rank 集合通信冒烟测试。使用 `--bypass --failed-ranks 2,3 --replica-size 2`，也支持连续多组故障。 |
| `ftccl_bypassctl.py` | 使用 `request`、`status`、`clear` 发布、查看或清理 bypass 控制文件；不启动训练，也不发送 `SIGKILL`。 |
| `megatron_env.sh` | 将 FTCCL 加载到原训练 worker：配置后端库、拦截库和 Python 适配器，不改变设备分配、网卡或模型参数。 |

## 成本感知自适应恢复（CAR）

CAR 是中间件策略层，不是第四种恢复机制。它先筛选 **checkpoint、bypass、migration** 的可行性，再按论文中的三个成本公式选择预计剩余完成时间最短的策略。监督进程确认 worker 故障后只发布一份决策，所有 worker 执行同一故障代次的决策。

复用现有资源分配和环境入口启动：

```bash
# 使用已分配的 Slurm 节点，或 FTCCL_HOSTFILE/FTCCL_SPARE_HOSTFILE。
bash ftccl_midware_dcu/scripts/run_megatron_hsdp_multinode.sh \
  --recovery-strategy migrate \
  --car-profile /path/to/measured-car-profile.json
```

这里的 `migrate` 仅选择已有的**预留备用资源分配路径**，不固定 CAR 最终的恢复策略。Demo 也可直接接收 `--car-profile`。若已有放置计划，不需要 demo 注入故障，可将原训练命令参数放入 `MEGATRON_ARGS` 数组：

```bash
python3 ftccl_midware_dcu/scripts/run_megatron_migration.py \
  --fault-mode --car-profile /path/to/measured-car-profile.json \
  --plan /path/to/placements.json --run-dir /shared/job/car-run \
  --master-addr coordinator-host --master-port 30620 \
  -- "${MEGATRON_ARGS[@]}"
```

运行目录必须是新的私有目录，并由训练节点和备用节点共享。监督进程继承现有平台环境，仅训练子进程启用 CAR 适配器。不传 `--car-profile` 时保留原有固定策略。仅设置 `FTCCL_HSDP_RECOVERY_STRATEGY=car` 不能替代监督进程及其放置计划、测量输入。

| 选中策略 | 实际执行行为 |
| --- | --- |
| Checkpoint | 停止剩余原 worker，在恢复资源上重启所有 rank，从指定 checkpoint 恢复；成本计入重放的样本。 |
| Bypass | 退出受影响的完整副本集合，保留有效幸存进程，重建通信组并恢复最新已提交状态。 |
| Migration | 保留幸存进程，仅在通过兼容性检查的备用资源上启动故障 rank，以原 world size 恢复最新已提交状态。 |

### 测量数据与决策记录

Profile 使用 `ftccl.car.profile.v1` schema。`configurations` 以 `car_profile.configuration_id(topology)` 为键，记录完整 `topology`、实测 `throughput`（**样本/秒**）及各策略阶段测量：

| Profile 字段 | 子字段；耗时单位为秒，带宽单位为字节/秒 |
| --- | --- |
| `checkpoint` | `restart_seconds`、`bandwidth_bytes_per_second`、`init_seconds` |
| `bypass` | `reconfigure_seconds`、`adapt_seconds` |
| `migration` | `allocate_seconds`、`bandwidth_bytes_per_second`、`join_seconds`、`adapt_seconds` |

使用 `ready.<rank>.json` 或 `car.profile.json` 中实际输出的拓扑/工作负载对象；bypass 需要对应缩容后的 world size 和优化器实例数。可用 `CostModel.observe_training(topology, samples, seconds)` 和 `CostModel.observe_recovery(strategy, topology, phases)` 构造或更新测量，再用 `CostModel.to_dict()` 序列化。测量必须来自同一执行路径和工作负载，不能填入任意示例常数。传输字节数、剩余样本和重放样本在故障时从实际提交状态计算，不沿用旧 profile 的状态大小。

无故障测量（demo 加 `--no-kill`）可输入空 profile：`{"schema":"ftccl.car.profile.v1","configurations":{}}`。它只记录当前配置吞吐量，**不会**生成未执行配置的吞吐量或未知恢复阶段耗时；自适应故障运行前需通过 profiling 补齐这些字段。多个策略可行却缺少测量时明确报错，不伪造成本，也不把缺少 profiling 当作物理不可行；只有一个策略可行时无需成本比较。

`car.decision.json` 记录故障代次、物理故障 rank、有效 rank、恢复点、可行性上下文与成本。`car.profile.json` 保存更新后的实测吞吐量和恢复耗时，不覆盖输入 profile。`restored.*.json`、`progress.*.json` 和 `result.json` 用于核验恢复状态、进程身份和后续进度。训练吞吐量测量排除 CAR 状态发布等待；恢复后首个迭代不用于稳态吞吐量更新。

### 当前适配范围

沿用现有 DP/HSDP 迁移限制：单次计划内的非协调 rank 故障，TP/PP/CP/EP=1，确定性数据加载。CAR 保持全局 batch 和样本目标；缩容后无法形成整数微批次时，bypass 不可行。模型和优化器分片必须能由完整副本恢复，备用设备须通过设备/软件兼容性与作业 rendezvous 检查。

当前 CAR 适配器使用原生 RCCL 中止和重建恢复通信组。从指定 checkpoint 迭代起，每次提交都同步写入完整运行时状态到 `iteration.<N>/`。首份快照作为 checkpoint 回滚点，后续快照提供最新提交的原地恢复状态。这种磁盘支持的实现有额外 I/O 和存储开销，**不代表**纯内存恢复或论文性能；快照会保留，运行前需预留足够空间。CAR 可能缩容，因此不能使用固定 rank 的 `--verify-state` 观察器及迁移状态比较 E2E。

CAR 提供不启动训练的单元、协议和已安装 wrapper 测试；真实 DCU 训练恢复与性能仍需单独验证，才能声明论文规模结果。已有 bypass/migration 验证不能自动作为 CAR 的验证结论。

## 运行训练示例

以下是可选的功能测试，不是接入现有训练任务的前置步骤。示例均从仓库根目录运行。模型使用模拟数据、小型 GPT 配置：2 层、hidden size 128、sequence length 64、BF16，TP/PP/CP/EP 均为 1。示例采用 `local` Transformer 实现，无需 Transformer Engine；这不代表它可以替代所有 Megatron 配置中的 Transformer Engine。

```bash
source env.sh
export MEGATRON_SKIP_UNIFIED_MEMORY_BUILD=1
export FTCCL_TRANSFORMER_IMPL=local
export FTCCL_NORMALIZATION=RMSNorm
export FTCCL_NO_PERSIST_LAYER_NORM=1
export FTCCL_UNTIE_EMBEDDINGS_AND_OUTPUT_WEIGHTS=1
export FTCCL_GLOBAL_BATCH_SIZE=4
export FTCCL_RUN_ROOT="$PWD/runs/example-$(date +%Y%m%d_%H%M%S)-$$"
mkdir -p "$FTCCL_RUN_ROOT"
```

这些本机示例假设训练使用设备 0–3，单节点迁移还需要空闲设备 4。改变资源分配时，应同步调整设备放置和 batch size。如果在容器内以 root 身份运行 OpenMPI，还需设置 `OMPI_ALLOW_RUN_AS_ROOT=1` 和 `OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1`。

Hostfile 启动器不再强制指定设备顺序：默认保留 worker 原有的设备可见性，只有显式设置 `FTCCL_DCU_VISIBLE_DEVICES_ORDER` 时才覆盖。不要为了照抄 demo 而覆盖调度器分配的设备掩码。

每次实验使用新的运行根目录；并行实验使用空闲且互不重叠的端口范围。Bypass demo 会删除并重建 `--sync-dir` 和 `--log-dir`，冒烟测试会删除并重建 `--sync-dir`，不要传入仓库根目录、共享数据目录或其他实验的目录。迁移会拒绝已存在的 `--run-dir` 或其相邻计划文件。

### Bypass demo

这个四 rank 示例使用两个副本，每个副本包含两个优化器分片。监督进程等待恢复准备完成后，杀死副本 1，即 rank 2、3；rank 0、1 在原进程中继续训练，不需要备用设备。

```bash
python3 ftccl_midware_dcu/scripts/run_megatron_hsdp_real_kill_demo.py \
  --world-size 4 --num-distributed-optimizer-instances 2 \
  --global-batch-size 4 --train-iters 12 \
  --transformer-impl local --normalization RMSNorm \
  --no-persist-layer-norm --untie-embeddings-and-output-weights \
  --failure-events 1 --failure-replica 1 --failure-delays 0 \
  --recovery-strategy bypass --master-port 30620 \
  --sync-dir "$FTCCL_RUN_ROOT/bypass-demo/sync" \
  --log-dir "$FTCCL_RUN_ROOT/bypass-demo/logs"
```

增加 `--no-kill` 并使用独立目录，可以运行无故障对照。故障运行成功时输出 `FTCCL_HSDP_REAL_KILL_PASS`，对照运行成功时输出 `FTCCL_HSDP_NO_KILL_PASS`。应保留逐 rank 日志和控制文件，检查恢复后确实发生了优化器更新，而不只是进程正常退出。此配置的 world size 和 global batch 均从 4 缩小到 2。

### Bypass E2E

为已分配的本机四个设备生成显式 hostfile：

```bash
printf '%s slots=4\n' "$(hostname)" > "$FTCCL_RUN_ROOT/training.hosts"
export FTCCL_HOSTFILE="$FTCCL_RUN_ROOT/training.hosts"
export FTCCL_MASTER_ADDR="$(hostname)"
export FTCCL_MASTER_PORT=30630
export FTCCL_NO_KILL_ITERS=12
export FTCCL_REAL_KILL_ITERS=12

bash ftccl_midware_dcu/scripts/run_megatron_hsdp_e2e.sh \
  --mode no-kill --topology 1111 --inner 2 --recovery-strategy bypass

bash ftccl_midware_dcu/scripts/run_megatron_hsdp_e2e.sh \
  --mode real-kill --topology 1111 --inner 2 --recovery-strategy bypass
```

`1111` 表示 TP=PP=CP=EP=1，是此 E2E 封装唯一接受的拓扑。`--inner` 表示分片组大小，优化器实例数为 `world_size / inner`。在 `1111` 拓扑下，`--inner 1` 对应不分片的 DP，更大的取值对应 HSDP。Bypass 后必须保留至少一个有效副本，且 rank 0 必须存活。

单次真实故障模式默认运行 200 次迭代，示例将其覆盖为 12。`--mode real-kill-3fail` 请求三次连续副本故障，默认运行 24 次迭代，需要足够多的可移除副本，不能直接用于上述只有两个副本的资源分配。本文工作流使用 `bypass`；参数解析器中出现其他策略名称，并不代表它们已经实现或验证。

### 迁移 demo

迁移保留四个 rank 的身份和 world size。此示例提交第 3 次迭代的快照，在训练继续推进后注入真实 rank 3 故障，再在本机设备 4 上恢复 rank 3。幸存 worker 不会被重启。

```bash
python3 ftccl_midware_dcu/scripts/run_megatron_migration_demo.py \
  --world-size 4 --num-distributed-optimizer-instances 2 \
  --global-batch-size 4 --train-iters 12 \
  --failure-rank 3 --snapshot-iteration 3 --spare-device 4 \
  --master-port 30640 --verify-state \
  --run-dir "$FTCCL_RUN_ROOT/migration-demo"
```

该 demo 默认使用上述 local/RMSNorm 模型配置。增加 `--no-kill` 并指定新的运行目录，可运行不中断的对照实验。成功标记为 `FTCCL_MIGRATION_DEMO_PASS`，监督进程结果记录在 `result.json`。`--verify-state` 额外记录逐 rank 最终状态和本地 loss；只有在故障运行中指定 `--compare-with CONTROL_RUN`，才会与对照实验比较。

Demo 生成计划，并以 `--fault-mode` 调用 `run_megatron_migration.py`。后者负责提交快照、确认计划中 worker 的退出、中止旧通信器、启动替代进程并协调恢复。不加 `--fault-mode` 调用核心脚本时，走的是独立的预定边界迁移路径，而不是这里的故障恢复实验。

### 迁移 E2E

复用上述四 slot 的训练 hostfile。备用 hostfile 可以填写同一台主机，但选定设备不能与训练设备重叠：

```bash
printf '%s slots=1\n' "$(hostname)" > "$FTCCL_RUN_ROOT/spare.hosts"
export FTCCL_SPARE_HOSTFILE="$FTCCL_RUN_ROOT/spare.hosts"
export FTCCL_MIGRATION_SPARE_DEVICE=4
export FTCCL_HSDP_INSTANCES=2
export FTCCL_MIGRATION_TRAIN_ITERS=12
export FTCCL_MASTER_PORT=30650

bash ftccl_midware_dcu/scripts/run_megatron_migration_e2e.sh \
  --failure-rank 3 --snapshot-iteration 3
```

脚本通过同一个共用启动器先运行对照，再运行故障实验。两者均启用 `--verify-state`，故障实验通过 `--compare-with` 读取对照目录。验收要求输出 `FTCCL_MIGRATION_E2E_PASS exact_state=1 exact_rank_local_losses=1`，且 `comparison.json` 为通过状态，不能仅以替代进程成功启动作为完成依据。输出位于 `FTCCL_RUN_ROOT` 下独立的 `migration-e2e-*` 目录，包含 `control` 和 `fault` 子目录。

### 共用资源分配与多节点启动器

`run_megatron_hsdp_multinode.sh` 由两条 E2E 路径共用，负责加载 `env.sh`、准备 hostfile、计算 world size 并调用对应 demo。配置好环境后，也可以直接调用：

```bash
bash ftccl_midware_dcu/scripts/run_megatron_hsdp_multinode.sh \
  --recovery-strategy bypass --failure-events 1 --failure-replica random

bash ftccl_midware_dcu/scripts/run_megatron_hsdp_multinode.sh \
  --recovery-strategy migrate --failure-rank 3
```

使用 Slurm 分配时，不设置 `FTCCL_HOSTFILE` 和 `FTCCL_SPARE_HOSTFILE`。Bypass 使用全部已分配节点；迁移将最后一个已分配节点保留为备用节点，因此至少需要两个节点。使用显式 hostfile 时，迁移必须额外提供 `FTCCL_SPARE_HOSTFILE`，其第一台主机提供替代设备。Hostfile 只描述已分配资源，不会申请资源；每个有效行都必须包含 `host slots=N`。

| 环境变量 | 含义 |
| --- | --- |
| `FTCCL_HOSTFILE`、`FTCCL_SPARE_HOSTFILE` | 显式训练/备用 hostfile，优先于 Slurm 推导出的放置方案。 |
| `FTCCL_SLOTS_PER_NODE` | 每个 Slurm 节点的训练 slot 数，默认 8。 |
| `FTCCL_HSDP_INSTANCES` | 优化器副本组数量，共用启动器默认 world/2。 |
| `FTCCL_MASTER_ADDR`、`FTCCL_MASTER_PORT` | rank 0 的 rendezvous 地址与端口，默认第一台训练主机和端口 30630。 |
| `FTCCL_RUN_ROOT` | hostfile、日志、同步文件和迁移结果的根目录，默认 `runs/jobs/${SLURM_JOB_ID:-manual}`。 |
| `FTCCL_NO_KILL_ITERS`、`FTCCL_REAL_KILL_ITERS` | 直接调用共用启动器时的迭代次数，默认 4 和 8；E2E 封装使用前文说明的各自默认值。 |
| `FTCCL_GLOBAL_BATCH_SIZE`、`FTCCL_TP`、`FTCCL_PP`、`FTCCL_CP`、`FTCCL_EP` | batch 与拓扑配置；迁移 demo 和 bypass E2E 要求 TP/PP/CP/EP=1。 |
| `FTCCL_MIGRATION_SPARE_DEVICE` | 备用主机上的设备编号，默认 0，不得与训练放置重叠。 |
| `FTCCL_MIGRATION_SNAPSHOT_ITERATION` | 提交快照的迭代编号，默认 3。 |
| `FTCCL_TIMEOUT_SECONDS` | Demo 超时时间，经共用启动器运行时默认 900 秒。 |

共用启动器还会传递 `FTCCL_NUM_LAYERS`、`FTCCL_HIDDEN_SIZE`、`FTCCL_SEQ_LENGTH` 和 `FTCCL_TRANSFORMER_IMPL` 等模型选项。直接调用 Python demo 时使用对应命令行参数，完整参数列表见其 `--help`。

## 通信测试与控制工具

通信冒烟测试独立于 Megatron 验证集合通信。其 bypass 模式发布请求，并使用受控退出或 no-op 的故障 rank 行为，不等同于训练 demo 中的真实 `SIGKILL`。冒烟测试 hostfile 中各节点的 slot 数必须一致。

```bash
bash ftccl_midware_dcu/scripts/run_smoke.sh \
  --hostfile "$FTCCL_HOSTFILE" \
  --build-dir "$PWD/ftccl_midware_dcu/build_lxc_hip" \
  --sync-dir "$FTCCL_RUN_ROOT/dp-smoke"

bash ftccl_midware_dcu/scripts/run_smoke.sh \
  --hostfile "$FTCCL_HOSTFILE" \
  --build-dir "$PWD/ftccl_midware_dcu/build_lxc_hip" \
  --sync-dir "$FTCCL_RUN_ROOT/dp-bypass" --bypass --dead-rank 3

bash ftccl_midware_dcu/scripts/run_hsdp_smoke.sh \
  --hostfile "$FTCCL_HOSTFILE" \
  --build-dir "$PWD/ftccl_midware_dcu/build_lxc_hip" \
  --sync-dir "$FTCCL_RUN_ROOT/hsdp-smoke" \
  --bypass --failed-ranks 2,3 --replica-size 2
```

成功标记分别为 `FTCCL_MIDDLEWARE_DCU_SMOKE_PASS` 和 `FTCCL_HSDP_SMOKE_SUITE_PASS`。如需在至少六个 rank 上测试连续 HSDP 集合通信故障，可使用 `--failed-ranks '2,3;4,5' --failure-events 2 --replica-size 2`。指定的 rank 必须存在、不能包含 rank 0，并且故障后必须仍有幸存进程。

查看已有 bypass 实验的控制目录：

```bash
python3 ftccl_midware_dcu/scripts/ftccl_bypassctl.py \
  --sync-dir "$FTCCL_RUN_ROOT/bypass-demo/sync" status
```

手动集成时，`request --replica 1 --world-size 4` 提交逻辑副本请求，由中间件解析；`request --rank 3 --world-size 4` 提交物理 rank 请求。这些命令会写入控制状态，不应向自动监督的实验额外发送。`--mark-killed` 只写标记，不发送操作系统信号。只有实验已停止且控制文件不再需要时，才能使用 `clear`。

`megatron_env.sh` 默认使用 `build_lxc`/`build_lxc_hip` 布局，支持前文的公共动态库路径。它不加载 `env.sh`、不选择网络插件、不改变模型参数，也不设置设备掩码。只在 bypass 训练 worker 中加载，不应向迁移或 MPI 监督进程加载。主要用法见“接入现有训练任务”。

## Llama 训练与 checkpoint 验证脚本

`Megatron-LM/examples/llama/` 提供以下训练入口和 checkpoint 保存/加载脚本。Checkpoint 重启用于基线验证，不等同于 FTCCL 幸存进程恢复或迁移验证。

| 脚本 | 作用与当前验证范围 |
| --- | --- |
| `run_ckpt_benchmark.sh` | Slurm 封装，选择模型启动器。必须指定 `--partition`、`--nodes`；支持 `--model`、`--parallel-mode`、`--ckpt-mode`、`--checkpoint_path`，通过 `--` 透传模型参数。`--dry-run` 写出并打印作业脚本但不提交；`--submit` 申请资源并启动训练。 |
| `run_llama70B.sh` | MPI 启动器：`<hostfile> <node_num> [训练选项]`；向 `train_llama70B.sh` 传递 checkpoint 和并行拓扑参数。 |
| `train_llama70B.sh` | Worker 入口：`<master_host> <master_port> [选项]`，rank 由 MPI 提供。实现 `--ckpt-mode=none|save|load`、DP/HSDP、checkpoint 格式及优化器/RNG 选项。 |
| `run_llama405B.sh` | 使用相同 hostfile/节点数接口的 MPI 启动器，向 `train_llama405B.sh` 透传参数。需要容纳该模型的资源分配。 |
| `train_llama405B.sh` | 405B worker，支持 DP/HSDP 和 checkpoint 保存/加载；不能假设它实现了全部 70B 专用选项。 |
| `run_llama8B.sh` | 现有 8B 训练启动器，未透传 70B/405B 启动器支持的通用 checkpoint 参数。 |
| `train_llama8B.sh` | 8B 训练 worker，未启用 checkpoint 保存/加载。保存/加载验证请使用具备该能力的 70B/405B 入口。 |
| `run_dp_ftccl.sh` | 旧 DP 封装，引用已删除的 `scripts/run_megatron_real_kill_demo.py`。不能作为当前验证入口；请使用前文 DP/HSDP 共用的 bypass 脚本。 |
| `train_dp_ftccl.sh` | 旧 DP 训练 worker，未接通 checkpoint 保存/加载；与当前 DP/HSDP 共用流程分开保留。 |
| `launch_with_binding.sh` | Worker 设备/NUMA 绑定辅助脚本：`<local_rank> <命令> [参数...]`。写死八设备顺序与 NUMA 映射，不是硬件无关入口。 |

### 前置条件与不启动训练的检查

启动前激活兼容的 Python/DTK/MPI 环境。启动器继承 `PATH` 和 `LD_LIBRARY_PATH`，不激活指定名称的 Conda 环境，也不加载私有安装路径。70B/405B worker 需要 Transformer Engine 和 FlashAttention。仓库及 worker 路径从脚本位置推导，各节点应以相同绝对路径访问仓库。

| 配置项 | 含义 |
| --- | --- |
| `LLAMA_ENV_SH` | 可选的站点环境脚本绝对路径。在 MPI 启动端、每个 worker 及生成的 Slurm 作业中加载。不设置时继承已配置的环境；脚本应可安全地重复加载。 |
| `LLAMA_DATA_PATH`、`LLAMA_TOKENIZER_PATH` | 数据集前缀和 tokenizer 目录。均默认 `MOCK`，用于功能检查；使用真实数据时需同时设置两项。 |
| `LLAMA_LOG_DIR` | 8B/70B/405B MPI 启动器的日志目录，默认为 `examples/llama/logs`。 |
| `LLAMA_LAUNCH_WITH_BINDING` | 可选的绑定脚本绝对路径，接口为 `<local_rank> <命令> [参数...]`。仓库默认脚本采用固定八设备/NUMA 布局；与资源分配不符时，应提供匹配的绑定脚本。 |
| `FTCCL_ROOT` | 可选的 Slurm 运行产物和旧 DP 封装根路径覆盖值；不设置时从仓库位置推导。 |

例如，仅在需要时配置共享站点环境和真实数据，以下示意路径需替换为实际安装路径：

```bash
export LLAMA_ENV_SH=/shared/config/training-env.sh
export LLAMA_DATA_PATH=/shared/data/train_text_document
export LLAMA_TOKENIZER_PATH=/shared/models/tokenizer
export LLAMA_LAUNCH_WITH_BINDING=/shared/config/bind-worker.sh
```

这些训练脚本不会自动启用 FTCCL；接入恢复运行时请参照前文“接入现有训练任务”。Slurm 模板每节点申请 `dcu:8`，使用前需核对调度器资源命名；对于已有资源分配，也可直接使用 MPI hostfile 启动器。

从仓库根目录执行以下命令只检查 Shell 语法和帮助信息，不提交作业、不启动训练：

```bash
(
  set -e
  for script in Megatron-LM/examples/llama/*.sh; do
    bash -n "$script"
  done
  bash Megatron-LM/examples/llama/run_ckpt_benchmark.sh --help
)
```

语法/帮助检查不能验证依赖导入、设备、checkpoint 内容或恢复结果。即使 `--dry-run` 也会在封装脚本配置的根路径下创建目录和作业文件，并非只读检查。

### 保存、加载并继续训练的验证

以下先运行 checkpoint 保存，再启动独立的加载/续训任务。从仓库根目录开始，并按前文配置环境和绑定；这些命令会启动训练。将 `HOSTFILE` 设置为资源分配 hostfile 的绝对路径，`NODES` 设置为选用的节点数。在 `CKPT_ARGS` 中保留已有可运行的模型/并行/batch 参数；下方选项用于 DP checkpoint 基线。未覆盖模型参数时，启动器采用 70B 默认配置，资源必须能容纳该模型及拓扑。Hostfile 的 slot 数需一致，batch 需与 DP 大小匹配。

```bash
cd Megatron-LM/examples/llama
: "${HOSTFILE:?Set an absolute allocation hostfile}"
: "${NODES:?Set the allocated node count}"
CKPT_RUN_ROOT=$(mktemp -d "$PWD/ckpt-validation.XXXXXX")
CKPT_PATH="$CKPT_RUN_ROOT/checkpoint"
CKPT_ARGS=(
  --parallel-mode=dp --ckpt-format=torch_dist
  --eval-iters=0 --eval-interval=1000000
)

LLAMA_LOG_DIR="$CKPT_RUN_ROOT/save-logs" \
  bash run_llama70B.sh "$HOSTFILE" "$NODES" "${CKPT_ARGS[@]}" \
  --checkpoint_path="$CKPT_PATH" --ckpt-mode=save \
  --train-iters=2 --save-interval=2 && \
LLAMA_LOG_DIR="$CKPT_RUN_ROOT/load-logs" \
  bash run_llama70B.sh "$HOSTFILE" "$NODES" "${CKPT_ARGS[@]}" \
  --checkpoint_path="$CKPT_PATH" --ckpt-mode=load --train-iters=3
```

两次运行必须使用同一共享 checkpoint 路径，并保持模型、并行和优化器配置一致。加载会恢复已保存的迭代计数：第 2 次迭代保存后，`--train-iters=3` 表示继续完成后续迭代，而非再训练三次。保存与加载之间不要删除 checkpoint。验证 HSDP 时，两次运行需一致配置受支持的 FSDP 格式、分片策略和 `--num-distributed-optimizer-instances`。70B 使用 `torch` 格式时保留 `--use-dist-ckpt`（当前 70B worker 对该格式默认开启）；不要将这组选项直接照搬到 405B。

验收需同时满足：日志在目标迭代报告 `successfully saved checkpoint`；预期分片及元数据齐全；第二次运行从同一路径报告 `successfully loaded checkpoint`，并成功完成后续训练迭代，所有 rank 均无错误。仅退出码、目录存在或一条加载日志都不足以判定通过。若要声明数值恢复等价，还需与配置一致的不中断对照比较恢复后的 loss/状态。

完整状态 checkpoint 开销对比需保存并恢复优化器和 RNG 状态，保持 fully parallel checkpoint save 开启。不要只在一侧加入 `--no-save-optim`、`--no-load-optim`、`--no-save-rng`、`--no-load-rng` 或 `--no-ckpt-fully-parallel-save`。记录模型、资源分配、格式、checkpoint 大小和保存/加载耗时；这些检查本身不等同于故障恢复延迟或论文规模性能验证。

## 测试

在 DCU 运行环境内执行恢复与启动器的定向回归测试：

```bash
source env.sh
export MEGATRON_SKIP_UNIFIED_MEMORY_BUILD=1
cd ftccl_midware_dcu

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q \
  tests/test_runtime_environment.py \
  tests/test_llama_launch_paths.py \
  tests/test_hsdp_recovery_state.py \
  tests/test_hsdp_runtime_dispatch.py \
  tests/test_hsdp_real_kill_launcher.py \
  tests/test_hsdp_e2e_launcher.py \
  tests/test_dp_real_kill_launcher.py \
  tests/test_migration.py \
  tests/test_migration_fault.py \
  tests/test_migration_multinode.py
```

CAR 的无训练测试另外覆盖决策、测量、真实文件协调协议、启动环境及已安装的 pretrain wrapper（设备和模型操作使用测试替身）：

```bash
FTCCL_ENABLE=0 MEGATRON_SKIP_UNIFIED_MEMORY_BUILD=1 \
  PYTHONPATH="$MEGATRON_HOME${PYTHONPATH:+:${PYTHONPATH}}" \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_car*.py
```

单元测试和启动器测试不能替代前文的真实 DCU demo 与 E2E 验证。

## 恢复语义与验证范围

Bypass 移除有效的完整副本，重建幸存通信组和训练组，恢复状态后以更小的 world size 继续训练。移除范围必须满足优化器分片和模型并行的依赖关系，不一定只是单个物理 rank。迁移则使用已提交的训练状态快照，在固定 world size 下替换一个计划中的故障 rank。本文两条故障工作流都要求 rank 0 保持存活。

小模型 bypass demo 和 E2E 已在单个 DCU 节点、四 rank、一次双 rank 副本故障的配置下验证。迁移已有单节点无故障对照与故障运行的完整状态/loss 一致性验证。这些结果不代表任意节点掉电、多次故障迁移或多节点 bypass 已验证通过。迁移 demo 当前将 TP/PP/CP/EP 限制为 1。

## 复现论文实验

记录 Git commit 和本地 diff、资源分配及生成的 hostfile、模型与拓扑、batch 和优化器配置、随机种子、故障放置以及完整逐 rank 日志。对比系统应使用匹配的配置，并保留前文说明的验收证据。

不要将启动器的 PASS 标记等同于性能验收。特别是 bypass 的 `recovery_latency`，测量的是从确认故障进程退出并发布 trigger，到 `recovery_ready` 的时间，而不是到首个成功的故障后优化器步。小型模拟数据示例属于功能验证，不是论文规模的性能结果。

## 许可证

仓库内的 RCCL 和 Megatron-LM 组件保留各自上游许可证，详见 `custom-rccl-dtk-26.04/LICENSE.txt` 和 `Megatron-LM/LICENSE`。
