# Dynamic_Checkpoint 阶段六

## 启用

沿用 `--recovery-strategy Dynamic_Checkpoint`、`EXAFT_BRIDGE_MIDWARE_LIBRARY`、`EXAFT_DYNAMIC_PROFILE_DIR` 和 `EXAFT_DYNAMIC_CONTROL_CONFIG`。在原有 Controller JSON 中按需增加 `cluster_manager`。以下是采集配置示例，路径和时区按实际部署填写。原有 `rollback_rate_per_hour` 或 `risk_file` 可同时保留一个，作为任务级退化输入。

```json
{
  "cluster_manager": {
    "work_dir": "/path/to/cluster-manager-work-dir",
    "naive_timezone": "Asia/Shanghai",
    "history_dir": "/path/to/cross-job-risk-history",
    "incident_labels_path": "/path/to/verified-root-cause-labels.json",
    "score_scale": 100,
    "min_node_hours": 100
  }
}
```

- `blacklist_path` 可覆盖 `BLACKLIST_PERSISTENCE_PATH` 或 `work_dir/blacklist.json`。`node_snapshots_path` 可覆盖 `work_dir/workspace/node_snapshots.json`。路径必须在训练容器内可读，带本地时间的记录按生产方时区解释。默认衰减半衰期为实际生产代码的 72 小时，可用 `decay_half_life_hours` 对齐部署配置。
- 同一统计口径的任务共用可写的 `history_dir`。在训练暴露和故障标签覆盖经核对后，配置 `coverage_confirmed: true` 和来源独立的 `shared_rollback_per_hour`。评分采用 `min(score / score_scale, 1)`，有足够的事前评分和已确认回滚才估计系数。缺少评分的节点使用基础节点风险。
- 节点名优先取各节点的 `SLURMD_NODENAME`，否则使用进程所在主机名，须和 Cluster Manager 键一致。历史任务标识包含 rendezvous ID、Profiler 路径和可用的 Slurm 作业及步骤编号。容器内重复使用相同路径和静态 rendezvous ID 时，通过 `EXAFT_DYNAMIC_RISK_RUN_ID` 为各任务指定唯一值，同一任务的各 Rank 和恢复代使用一致的值。
- `experiment: true` 将暴露、评分和回滚记录写到 `history_dir/experiment`，并允许显式提供 `experimental_score_beta`。正式任务读写 `history_dir/production`。
- 原因标签文件使用 `{"version":1,"experiment":false,"labels":[...]}`。每条标签需包含 `incident_id`（用历史故障记录中的 `run` 和 `generation` 调用 `RiskHistory.incident_id`）、`node`、`independent_node_fault`、`source`、带时区的实际故障时刻 `occurred_at` 和标签确认时刻 `observed_at`。ExaFT 的启动器故障回执和恢复记录用于核对丢失步数。评分校准使用独立证据确认的故障时刻和该时刻之前已读取的评分。
- Controller 日志的 `inputs.risk_selection` 记录原始与选用的任务风险率、节点、评分、校准及退化原因。`inputs.candidate` 记录 Cost Model 选出的间隔，`previous` 和 `plan` 记录旧计划和实际应用的计划。

## 验证入口

- `samples/` 中两个样本由阶段六核对的 Cluster Manager `PersistenceManager.save` 和 `NodePoolProxy._save_snapshots` 生成，内容是受控夹具。
- `TZ=UTC python3 -B replay.py <阶段五 dynamic/profile> <Cluster Manager 的 node_blacklist_manager.py> <新输出目录>` 离线回放阶段五第 12 步的实测 Profiler 数据。使用原生序列化器依次发布 0 分和上调后的记录，核对完整风险及间隔结果。
- `bash run_live.sh "$EXAFT_ROOT" "$BRIDGE" "$CORE" "$CLUSTER_MANAGER" "$RUN_DIR"` 是已授权 Slurm `test` 分配内单节点 2 DCU 的实验入口。`RUN_DIR` 是本次实验的空目录。设置 `EXAFT_TEST_MIDDLEWARE` 指向已有的已构建库。脚本依次运行固定间隔对照和动态策略，动态组第 25 步前向 Rank 1 发信号，比较恢复后的 Loss、状态和 Rank 保存计划。实验收尾清理本次 Checkpoint，保留日志、指纹和清理记录。
