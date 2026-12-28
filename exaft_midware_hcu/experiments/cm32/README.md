# Cluster Manager 主控的整节点恢复实验

该目录包含 32 台训练节点、每台 8 张 HCU 的实验源码。冷启动和热备各增加一台备用节点。Cluster Manager 确认内层 Slurm 的故障节点已退出原作业且状态为 DOWN 后，触发节点替换。ExaFT 负责启动或激活替代进程，组织其余进程重新入组，并通过 Megatron Bridge 恢复最近一次全局提交的异步检查点。

实验仅处理一次指定非首节点的下线。启动入口和故障注入均需显式选择。请只在授权的隔离实验资源中运行。

## 准备源码和依赖

从仓库根目录执行以下命令。将 `CM_ROOT` 设为包含 `cluster_manager/` 的源目录。

```bash
cd exaft_midware_hcu/experiments/cm32
python3 -B stage.py "$CM_ROOT"
python3 -m pip install --target stack/lib requests pytz
bash start.sh --help
```

`stage.py` 根据 `base.json` 核对源文件，将两个项目的控制端代码复制到新建的 `stack/`，仅在副本上应用 `patches/`。已有副本时脚本会停止。训练容器直接挂载本仓库的 `exaft_midware_hcu/`。两侧通过 `cm_exaft/manager.py` 和 `cm_exaft/launcher.py` 对接。

在本目录下按下表准备外部依赖。源码分支不含第三方源码树、镜像、二进制库、检查点或实测数据。

| 路径或变量 | 运行要求 |
| --- | --- |
| `Megatron-bridge-das/` | Bridge 0.8.0，`3rdparty/Megatron-LM/` 使用 Core 0.21.0，含匹配 CPython 3.12 的数据集扩展 |
| `runtime/slurm/`、`runtime/munge/` | 实验专用安装目录，内层 Slurm 支持作业扩展 |
| `runtime/libexaft_midware.so` | 从当前源码构建并与训练镜像兼容的 ExaFT HCU 中间件 |
| `WS_IMAGE` | 每节点已就绪的相同镜像 ID，取 64 位十六进制部分。训练环境包含 PyTorch、HIP、RCCL、NVRx、Transformer Engine、Apex 和 SHCA 插件 |
| `FT_GRES` | 运行 `start.sh` 前导出集群实际的单节点资源请求，格式为 `资源名:型号:8` 或 `资源名:8`。离线检查无需设置 |
| `config.sh` | 核对分区、网络接口、设备组和共享目录。训练数据和日志需在各节点同路径可见 |

在与镜像匹配的 DTK 编译环境中构建算子记录库，然后执行离线检查。

```bash
g++ -std=c++17 -D__HIP_PLATFORM_AMD__ -O2 -shared -fPIC -I/opt/dtk/include \
  -L/opt/dtk/lib -Wl,-rpath,/opt/dtk/lib -Wl,-z,defs \
  experiment/blas_trace.cpp -o experiment/blas_trace.so -lhipblaslt -ldl
bash check.sh
```

## 运行

从外层 Slurm 登录会话传入已有作业号。仅在已分配的计算节点运行训练。三条命令按需单独使用。

```bash
bash start.sh healthy "$JOB_ID"
bash start.sh cold --inject "$JOB_ID"
bash start.sh warm --inject "$JOB_ID"
```

`bash start.sh matrix --inject "$JOB_ID"` 会在两种梯度规约配置下分别执行热备、冷启动和健康对照。`--inject` 允许在本轮私有 Slurm 中将最后一台训练节点设为 DOWN，并停止该节点属于本轮的训练容器。每组退出后，清理脚本核对进程退出记录和检查点目录身份，并回收本组检查点。日志保存在 `FT_RESULTS`，精度记录保存在 `FT_STORAGE`。
