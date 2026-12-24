# Dynamic_Checkpoint 阶段三

## 运行时采集

在已有的 Bridge 启动命令前设置 `EXAFT_DYNAMIC_PROFILE_DIR` 指向本次启动专用的可写目录。Slurm 容器运行时使用已挂载的路径。可选 `EXAFT_DYNAMIC_PROFILE_RESERVE_BYTES` 设置安全预留，默认 2 GiB。每次启动使用独立目录，弹性恢复的各代进程使用同一个目录。

```bash
export EXAFT_DYNAMIC_PROFILE_DIR=/path/to/this-run/profile
export EXAFT_DYNAMIC_PROFILE_RESERVE_BYTES=2147483648
# 按已有的 --recovery-strategy Dynamic_Checkpoint 命令启动
```

`profiler.read_events(directory)` 返回各 Rank 的训练和写入进程 JSONL。请求标识由启动 ID、弹性代数、保存步和本代保存序号组成。时间段用节点单调时钟记录，`wall_ns` 用于标记事件时间。各 Rank 原生完成回调、后台写入时间及共享缓冲区标识均有原始记录。

`profiler.summarize(events, window=20)` 返回最新代的 `job`、`nodes`、`ranks` 视图。每个指标有 `value`、`unit`、`valid`、`samples` 和 `updated_ns`（Unix 时间纳秒）。缺样本的指标返回空值。时间指标对每个对齐的 Step 或请求取相关 Rank 的最大耗时，再对窗口样本取中位数。先出现的热身 Step 和被跳过的优化 Step 不进耗时窗口。评估和初始化从训练 Step 调用范围排除。

Bridge 源码位置以 `Megatron-bridge-das/src/megatron/bridge/training/` 为根。NVRx 位置以容器内的 `nvidia_resiliency_ext/checkpointing/async_ckpt/` 为根。验证使用 Bridge 0.8.0、Core 0.21.0、NVRx 0.7.0+dtk2610.torch2130.2611241457.g887e2d、Torch 2.13.0、HIP 7.2.26365 和 DTK 26.10。

| 参数 | 原生采样位置 | 计算与单位 |
| --- | --- | --- |
| τ | Bridge `train.py:872 train_step` | 无本节点实际后台写入重叠的 Step 耗时，秒 |
| D | Bridge `train.py:1356 save_checkpoint_and_time`、`checkpointing.py:1270 save_checkpoint`，NVRx `filesystem_async.py:214 prepare_write_data` | 保存前台时间减掉积压等待与前台实际等待的队列部分，秒。原始 GPU 到 CPU SHM 暂存准备分别记录 |
| Q | NVRx `core.py:514 PersistentAsyncCaller.schedule_async_call`、`:745–765` worker 取任务及进入预载 | 前台调用提交至后台开始预载，含队列传输。没有预载时到进入写入，秒。无分片 Rank 无样本 |
| W | NVRx `core.py:752–764` worker 执行 `async_fn`，`filesystem_async.py:506–560 get_save_function_and_args` | 原生后台写函数经过的时间，秒。无分片 Rank 无样本 |
| B | NVRx `core.py:557–605 is_current_async_call_done`、`:878–879` SHM 复用时的本地阻塞完成检查 | 前台准备阶段为旧请求轮询等待的时间，秒。训练末尾等待另由原生流程处理 |
| I | FTCCL 对齐 Bridge Step 和同节点 writer 区间 | 有写入重叠的 Step 与干净 Step 的中位数差，秒。有两组有效样本才给值 |
| S | Bridge `checkpointing.py:1770–1788` 原生完成回调及全局屏障，NVRx writer 的 `checkpoint_dir` | 全局完成后由 Rank 0 汇总该快照目录的常规文件字节数 |
| M | NVRx `filesystem_async.py:163–172` SHM 缓存和 `:446–467` 在途张量、ByteIO | CPU SHM 暂存缓存和在途缓冲区分别采样，字节。节点内用设备号、inode 和存储偏移识别同一共享存储，任务汇总按节点求和。ByteIO 和私有 Tensor 计入可辨识的在途输入，后台的临时工作内存不在采样范围 |
| C | Linux `/proc/meminfo`、`/dev/shm`、cgroup 内存限制 | 取可观测主存、共享内存及容器限制中的最小可用量，扣除预留并在零截断，字节。任务预算按最小节点余量 |
| k_current | Bridge `train.py:513–528` Step 返回以及 `:612` 迭代步推进 | 最后一个有效完成的训练迭代步 |
| k_durable | Bridge `checkpointing.py:901 DefaultCheckpointManager.load`、`:1781–1788` 全局屏障，FTCCL `strategy.py:115–127` 恢复登记 | 原生返回的已加载恢复步或 Rank 0 在全局完成回调后观测到的持久化步 |
| A | FTCCL `profiler.summarize` | `k_current - k_durable`，步。尚无确认的可恢复 Checkpoint 时无值 |

`I` 反映本次观测到的 Step 时间差。未观测到后台重叠的短实验只能给基础耗时。使用 Profiler 有日志、缓冲区采样和文件大小扫描开销。

## 历史故障率

`historical_faults.json` 仅含合成样例，供离线单元测试和接口演示使用。

`risk_model.historical_task_rate` 按任务墙钟时长计算 `N/H`，`explicit_task_rate` 支持显式输入并保留调用方声明的事件或回滚口径。输出保留单位、来源、有效性、计数和分母。

`pooled_node_base_rate` 接受已核对的 `NodeExposure` 和 `NodeIncident`，合并同一节点重叠参训区间，并以跨告警来源稳定的根因事件 ID 去重。估计量为独立节点回滚事件数除以累计参训 node-hour，含零事件节点。事件本身与回滚标签分别按可获知时间设置截止。缺覆盖或标签时，结果无值。

`adjusted_node_rate` 接受调用方校准的系数及同口径归一化 Cluster Manager 评分，用 `λ_b exp(β_s·Score + Σ β_k·x_k)` 计算节点率。校准和观测须在预测截止时间已可获得。生产使用时需单独校准节点基线和风险回归系数。`aggregate_task_rate` 对分配中的独立节点求和，共享回滚率有独立数据时只加一次。

Cluster Manager 路径以 `cluster-manager/hcu-training-reliability/cluster_manager/` 为根。

| 数据 | 现有读取位置 | 当前用途 |
| --- | --- | --- |
| `blacklist.json` | `config/global_config.py:37` 配置保存位置，`node_management/node_blacklist_manager.py:144–189 FaultRecord`，`:210–216 NodeRecord.add_fault` | 告警有时间、故障码、卡号、训练步。缺独立根因 ID 和回滚结论。`uptime_hours` 是两次告警的间隔 |
| 节点评分 | `node_management/node_blacklist_manager.py:376 ScoringEngine.compute_score`、`:553 save` | 当前评分可供运行时读取。历史标定需要保存当时可见的评分 |
| `workspace/node_snapshots.json` | `monitor/nhc_monitor.py:717`、`:1214 _save_snapshots` | 分配快照可用于对照资源变化。精确节点参训窗口还需训练启动、健康退出和重启记录 |
| `workspace/node_status.json`、`hw_summary.json`、`hw_detail/` | `monitor/nhc_monitor.py:79–82`、`:252 _perform_hw_check`、`:283 _save_hw_detail_by_node`、`:532 _update_node_status` | 复用已有采样。历史匹配保留故障前快照及无故障时段 |
| 当前任务节点 | `node_management/slurm_manager.py:182 wait_for_nodes`、`:204 expand_nodes` | 从当前 Slurm 作业节点列表确定需要聚合的节点 |

## 验证入口

在计算节点运行 `compute.sh` 前，将 `EXAFT_TEST_IMAGE` 设为训练镜像，`EXAFT_TEST_MIDDLEWARE` 设为编译好的 `libexaft_midware.so` 的绝对路径。首次运行时，将 `EXAFT_TEST_HF_CACHE` 指向含 `hub/` 的预填充缓存目录。

```bash
python3 -B exaft_midware_dcu/tests/test_dynamic_checkpoint_profiler.py
python3 -B exaft_midware_dcu/tests/test_dynamic_checkpoint_risk_model.py
```

小规模实机验证沿用 `compute.sh` 和 `train_case.sh`，使用已经验收的 Llama 3.2 1B 训练配置，单节点双 DCU、固定每两步保存、共六步。复用阶段二同配置精度基线。第 2 步完成全局提交后，在第 3 步杀 Rank 1，由 FTCCL 原有恢复启动器加载第 2 步。实验目录保留启动命令、各 Rank 日志、恢复记录、精度结果、原始采集及摘要，最后清理 checkpoint 数据。
