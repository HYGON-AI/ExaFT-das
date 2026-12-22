# Dynamic_Checkpoint 阶段五

动态调度由 `FTCCL_DYNAMIC_CONTROL_CONFIG` 显式启用。`--recovery-strategy Dynamic_Checkpoint` 单独使用时，继续采用 Bridge 的固定保存间隔。动态调度要求为 `checkpoint.save_interval` 提供正整数作为初始间隔，并将 `FTCCL_DYNAMIC_PROFILE_DIR` 指向所有 Rank 可读写的共享目录。各 Rank 使用同一份控制配置和训练参数。

## 启动

在已配置 Megatron Bridge 和 FTCCL 中间件的计算环境执行。下例沿用 Bridge 的原生模型、数据和 Checkpoint 参数。多节点采用已有的 torchrun rendezvous 参数，各节点使用同一个恢复目录和 Profiler 目录。

```bash
export FTCCL_BRIDGE_MIDWARE_LIBRARY="/path/to/libftccl_midware.so"
export FTCCL_DYNAMIC_CONTROL_CONFIG="/path/to/stage5_control.json"
export FTCCL_DYNAMIC_PROFILE_DIR="/shared/run/profile"
export FTCCL_DYNAMIC_RECOVERY_DIR="/shared/run/recovery"
mkdir -p "$FTCCL_DYNAMIC_PROFILE_DIR" "$FTCCL_DYNAMIC_RECOVERY_DIR"

python3 -u ftccl_midware_dcu/scripts/run_megatron_bridge_dynamic_checkpoint_recovery.py \
  --standalone --nproc-per-node=2 --max-restarts=2 --no-python \
  bash ftccl_midware_dcu/scripts/run_megatron_hsdp_multinode.sh \
  --recovery-strategy Dynamic_Checkpoint "$BRIDGE_RECIPE" \
  --config-file "$TRAINING_CONFIG" checkpoint.save=/shared/run/checkpoints \
  checkpoint.save_interval=2 checkpoint.most_recent_k=3
```

工作进程经现有启动器把 FTCCL 库载入 `LD_PRELOAD`。恢复启动器需要本次运行新建的恢复目录。调度要求持久化 CPU SHM Checkpoint，并保留至少两份 Checkpoint 的容量。

## 控制输入

- [stage5_control.json](stage5_control.json) 是功能实验配置。评估周期、候选间隔、冷却期和最小改变量按训练步计数。`window_steps` 限定训练步统计窗口，也限定用于估计保存开销的近期保存请求数，仍在途的请求继续保留。确认次数按连续评估结果计数。有效期和通信超时单位为秒。`risk_jump_fraction` 是相邻有效任务回滚率的相对增幅。
- 风险字段二选一。`rollback_rate_per_hour` 是显式的任务回滚次数每小时。`risk_file` 指向独立风险生产者原子更新的 JSON 文件，可相对于控制配置目录写路径。字段为 `rate`、`scope="task_rollback"`、`unit="1/hour"`、`observed_ns`（Unix 纳秒）、`source` 和 `valid=true`。历史硬件事件次数与任务回滚次数使用不同口径。
- 协调 Rank 读取当前 elastic generation 的 Profiler 事件，使用各步参与 Rank 的关键路径和各节点的剩余 SHM 预算。缺失、过期或无可行候选时保留现有计划，并记录原因。

## 保存与恢复

- Bridge 在每步末尾的 `train.checkpoint_and_decide_exit` 内使用固定间隔取模。FTCCL 在此调用边界根据绝对步数开放原生保存分支，退出该调用后恢复原始配置。到期保存、Bridge 的强制保存和最后一步仍经原生 `save_checkpoint_and_time`，同一步的重复保存入口会被抑制。
- 协调 Rank 通过独立、有超时的 Gloo 进程组分发计划。参与 Rank 核对 generation、已完成步数和上一版本，全部到达确认屏障后才在各自进程内生效。通信失败时由原有 FTCCL elastic 恢复启动器重建 worker group。
- `DynamicCheckpointManager` 使用 Bridge 原生保存、加载和异步完成接口。原生全局提交之后，Rank 0 在该 Checkpoint 下原子写入 `ftccl_save_plan.json`，随后已有的恢复标记才指向该目录。计划来自该次保存触发时的状态，保存触发和后台写完两个事件均不会单独推进可恢复步数。恢复时优先使用原生已加载步数对应的计划。早期 Checkpoint 缺少计划时使用显式配置的初始间隔。
- 自动恢复时，各节点的启动器重新读取 Checkpoint 目录并打开原生元数据。动态模式同时检查计划文件。各节点都确认可读后，才启动新一代工作进程。`restarting.*.json` 中记录本节点文件可见性检查耗时。
- 每个 Rank 的决定、保存触发和提交记录写入 `$FTCCL_DYNAMIC_PROFILE_DIR/controller/`。实验脚本 `run_stage5.sh` 由已分配的 Slurm 计算步骤调用。它记录训练命令、每步 Loss、原生 Checkpoint 事件、最终状态指纹及清理结果。
