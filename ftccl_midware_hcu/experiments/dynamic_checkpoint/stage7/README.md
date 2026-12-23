# Dynamic_Checkpoint 阶段七

## 配置

沿用阶段六的 `--recovery-strategy Dynamic_Checkpoint`、`FTCCL_BRIDGE_MIDWARE_LIBRARY`、`FTCCL_DYNAMIC_PROFILE_DIR` 和 `FTCCL_DYNAMIC_CONTROL_CONFIG`。在现有 Controller JSON 的 `cluster_manager` 对象中，`work_dir` 指向 Cluster Manager 的实际部署目录。默认读取 `workspace/hw_summary.json`、`workspace/hw_detail/` 和 `workspace/node_status.json`，对应路径可用 `hw_summary_path`、`hw_detail_dir` 和 `node_status_path` 单独配置。

硬件和 NHC 输入的默认有效期分别为 600 秒和 360 秒，对应现有默认采集周期的两倍。通过 `max_hardware_age_seconds` 和 `max_health_age_seconds` 与实际采集周期对齐。HCU 显存取各卡原始百分比的最大值并归一化，主机内存和 Swap 使用 `used / total`。利用率和功耗从设备明细留档，集群摘要用于核对采集。节点健康值以 `normal=0`、`abnormal=1` 进入拟合。

`risk_mode` 默认为 `auto`。也可手动选择 `A` 基础、`B` 健康或节点评分、`C` 硬件、`D` 联合。每个节点选用当前可用且具备有效校准的特征子集。保留完整节点小时、已确认独立回滚、事前采集与读取时间，以及独立来源的共享故障率。来源不齐时使用可用子模型、基础风险或原有任务级风险输入。生产系数由标签和实际暴露拟合。

Controller 日志中的 `inputs.risk_selection.nodes` 给出节点模式、归一化输入、实际采用的特征、系数、事件数和观测时间。生效间隔、候选间隔和旧间隔沿用现有 Controller 日志字段。

## 综合实机对照

`run_live.sh` 在已分配的两节点 Slurm 作业中运行。先执行 `fixed`，再执行 `dynamic`，两次提供 FTCCL、Bridge、Core 和同一个实验目录。实验目录的 `cm-source/` 保存审核过的 `nhc_monitor.py`、`fault_detection.py` 和 `node_blacklist_manager.py`。原始采集和序列化复现见 [采集说明](cluster_telemetry.md)。

对照使用每节点 2 张 HCU、PP=2、120 步、全局批量 8。动态组在原有 Controller 决策后发布训练期间采集的真实硬件数据，并用 Cluster Manager 原生序列化器发布受控评分。拟合历史明确写入实验命名空间，采用受控标签触发可观测的间隔变化。第 93 步前给 Rank 1 注入单次故障，沿用原恢复启动器并与固定间隔对照比较。实验日志和 Checkpoint 清理记录保留在本次实验目录。

`FTCCL_STAGE7_NODES=1` 可在分配中的指定节点运行单节点对照，使用 2 张 HCU、全局批量 4。发布器另可读取事先合法采集的 NHC 报告，采集脚本只读取硬件和分配数据。

单独复查在线发布时，可执行 `online`。该入口预留 240 步用于实时采集和展示 Controller 决策，故障恢复精度由 `fixed`／`dynamic` 对照验证。
