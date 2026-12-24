# Dynamic_Checkpoint 阶段四

## 计时口径

Profiler 的 `_request_values` 将所有阻塞区间裁剪到本次前台保存区间后取并集。该并集包括 SHM 复用等候，以及前台实际等到后台开始预载的部分。没有预载等待的后台 Q 从前台成本计算中排除。每 Rank 每次保存满足 `D + B_save = T_foreground`。任务和节点视图按每次请求的最长前台 Rank 成对统计，报告中的各列中位数分别计算。

Bridge 的 `train.py:409–411` 每步前调用非阻塞 `finalize_async_saves`，`train.py:831–861` 结束时 drain。其 `checkpointing.py:524–550` 对接 NVRx `AsyncCallsQueue.maybe_finalize_async_calls`。NVRx `core.py:971–1002` 确认 worker 完成后执行旧的回调序列，Bridge `checkpointing.py:1770–1788` 在其中保存训练状态、更新 Tracker 并执行全局屏障。Profiler 新增 `finalize` 和 `publish_begin` 原始记录，沿用原有 `commit`，并在 `memory` 中记录本次请求的存储 ID。观测开销包含少量 JSONL 记录和文件大小扫描。

- 保存中的 drain 及回调已位于前台时间里。校准先扣出观测到的等待和回调区间，然后在对应的推演位置分别计一次。
- 训练循环中的待处理轮询进入保存相关开销。原生正常退出专用 drain 单独记录。
- 后台 W 和预载区间保留原始时间，实际阻塞才进入 B。原有 `I` 字段仍为实测 `Δτ_bg`，原始样本数和更新时间随输入保留。

## 计算与搜索

`cost_model.py` 的 `inputs_from_profile` 校准稳定保存布局下的代表请求，并读取当前已完成步、全局提交步、在途写入、节点内存安全预算。计时先按本 Rank 单调时钟求差，跨节点只比较时长。预测使用每步同步的任务时间线、每 Rank 的单一持久化 writer 以及 CPU SHM 预载握手。候选均从同一观测点推演相同数量的已完成训练 Step。首个预测保存点为 `max(k_current+1, last_save_step+f)`。观测窗口包括最后一步触发的保存，排除程序退出专用 drain。

| 项目 | 使用方式 |
| --- | --- |
| 基础训练 `τ` | Profiler 的任务级干净 Step 耗时，秒/Step |
| 保存 `D/f` | 每次保存的前台准备和成功提交成本按 `f` 摊销，另将候选窗口内付出的非阻塞轮询折入这项。等价于用 `D = D_core + T_publish + f×T_poll/H_steps` |
| 积压 `B` | 复用门口只等待在用缓冲区剩余占用时间。单缓冲时每次是 `max(0,L_reuse−T_gap)`。新请求在预载握手时等待旧写入完成的部分也进入 B |
| 干扰 `I` | `I=p_bg×Δτ_bg`，每步与全部实际 writer 区间的重叠只计一次 |
| 未保护步数 `Ā` | `∫(k_current−k_durable)du/H`。前台返回或后台写完后，继续等全局提交才推进 durable |
| 回滚 `R` | `λ×C_run×Ā×τ`。由 `RiskEstimate` 的次/小时除以 3600，历史事件率需显式开启场景。默认估计故障次数超过 0.1 次/保存周期或重算区间时，模型标为超出一阶近似范围 |
| 总成本 `J` | `C_run+R`，其中 `C_run=τ+D/f+B+I`，各成本为秒/Step |

内存按主机和存储 ID 去重。已有缓存从新增申请中扣除，正在写入的缓存先等待，独立请求可在提交前同时占用各自的临时输入。每节点将预计峰值新增内存和 Profiler 的安全剩余预算比较，预算已考虑主机、共享内存和可观测容器限制。后台 writer 串行，原生预载和复用等待限制积压。内存采样只覆盖可辨识的 Checkpoint 缓冲区。

调用方显式传入正整数搜索上下界及预测步数。枚举后选择 J 最低的可行候选，平局选较小间隔。缺少基础/重叠样本、完成状态、可用节点预算或可靠的任务回滚率时，接口返回状态和原因。结果包含候选成本分解、逐节点新增内存、积压峰值及预测保存和提交时间。

## 使用

在可导入 `exaft_megatron_patch` 的 Python 环境调用纯离线接口。

```python
from exaft_megatron_patch.recovery_strategies.Dynamic_Checkpoint.profiler import read_events
from exaft_megatron_patch.recovery_strategies.Dynamic_Checkpoint.cost_model import solve_profile
from exaft_megatron_patch.recovery_strategies.Dynamic_Checkpoint.risk_model import explicit_task_rate

def estimate(profile_dir, rollback_events_per_hour, f_min, f_max, horizon_steps):
    risk = explicit_task_rate(rollback_events_per_hour, scope="task_rollback")
    return solve_profile(read_events(profile_dir), risk, f_min, f_max, horizon_steps=horizon_steps)
```

`inputs_from_profile(..., calibration_events=...)` 支持同一 Rank 布局的留出日志，`predict` 计算单个候选，`solve` 接受已整理的 `Inputs`。标准接口要求原生 finalize 观测。阶段三日志有写完和提交时间，缺少轮询及回调起止。单节点历史回放显式使用 `legacy_trace=True`，用写完/等待结束至全局提交的区间估计发布尾部，用已有相邻 Step 时间戳估计轮询代理值。后者可能包含其他训练循环工作。

## 验证

```bash
python3 -B exaft_midware_hcu/tests/test_dynamic_checkpoint_profiler.py
python3 -B exaft_midware_hcu/tests/test_dynamic_checkpoint_cost_model.py
python3 -B exaft_midware_hcu/tests/test_dynamic_checkpoint_risk_model.py
python3 -B exaft_midware_hcu/experiments/dynamic_checkpoint/cost_model_offline.py \
    --evidence /path/to/extracted-stage3-evidence --output /path/to/results \
    --f-min 1 --f-max 3200 --horizon-steps 12000
```

离线示例使用合成事件率。模型依据为 [Cicero，EuroMLSys 2026](https://doi.org/10.1145/3805621.3807617)。
