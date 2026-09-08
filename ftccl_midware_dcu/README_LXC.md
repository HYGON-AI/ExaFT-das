# FTCCl HSDP Forward Recovery Middleware

`README_LXC.md` 只记录 HSDP forward recovery 中间件、验收命令和实验结果。原 DP 中间件的说明保留在 `README.md`。

## 目标与边界

目标是在不修改 Megatron-LM 源码的情况下，把原 `megatron/training/forward_recovery/` 的 HSDP 恢复语义迁移到 `/workspace/ftccl-hsdp`：

```text
完整 logical replica 被 SIGKILL
→ middleware 生成 physical failed ranks
→ FCCL 中断故障 communicator
→ Python 主线程重建 PG 和 Megatron 并行组
→ 恢复 model / optimizer / scheduler / RNG / dataloader
→ 重跑故障 iteration
→ 继续训练到目标 iteration
```

边界：

- 原 DP 路径保留，HSDP 通过 `FTCCL_RECOVERY_MODE=hsdp` 显式启用。
- 不修改 `/workspace/fccl` 和 `/workspace/Megatron-LM`。
- 不写死 GPU 数、rank、inner/outer 或 replica 列表。
- 运行时只处理 global 和当前 rank 真实所属的 HSDP/FSDP ProcessGroup，不枚举全局通信组。

## 代码分层

```text
ftccl_lib/
  FCCL/NCCL survivor topology、replica plan 和 recovery flag。

ftccl_midware/src/ftccl_midware.cu
  LD_PRELOAD 拦截层；记录实际 communicator，处理 collective/P2P host interrupt。

ftccl_midware/python/ftccl_megatron_patch/state.py
  logical replica、dense/expert replica、EP strict/expand closure、恢复状态。

ftccl_midware/python/ftccl_megatron_patch/runtime.py
  communicator warmup/binding、PG 销毁与重建、训练状态恢复、rerun reset。

ftccl_midware/python/ftccl_megatron_patch/installer.py
  保留原 DP patch，并按 recovery mode 安装 HSDP patch。

ftccl_midware/scripts/run_megatron_hsdp_real_kill_demo.py
  只负责启动 ranks、指定 logical replica/故障次数、执行 SIGKILL 和汇总结果。

ftccl_midware_dcu/experiments/run_megatron_hsdp_stress_matrix.py
  只负责 TP/PP/CP/EP 组合编排、日志目录和 JSONL 结果汇总。
```

## Replica 语义

- Dense model parallel: `TP * PP * CP`。
- Expert model parallel: `expert_TP * PP * EP`，`expert_TP` 默认等于 `TP`。
- SP 只随 TP 使用，不参与 replica 乘法。
- `EP=1` 沿用 dense HSDP replica。
- `EP>1` 默认 `strict`；`strict` 要求 requested replica 同时完整覆盖 dense/expert replica，`expand` 使用二者的最小共同闭包。
- rank 0 replica、越界 replica、无 survivor 和 shrink 后无法整除的拓扑会被拒绝。
- 表中 `inner` 按 dense full hybrid-DP group 记录：`inner = (world / (TP * PP)) / outer`，`outer` 即 `--num-distributed-optimizer-instances`。

## 直接启动

在 `43060` 的 `lxc2` 内：

```bash
cd /workspace/ftccl-hsdp/ftccl_midware
```

单个 `1222` strict real-kill 例子：

```bash
python3 scripts/run_megatron_hsdp_real_kill_demo.py \
  --world-size 8 \
  --tp 1 --pp 2 --cp 2 --ep 2 \
  --num-distributed-optimizer-instances 2 \
  --num-experts 4 \
  --untie-embeddings-and-output-weights \
  --num-layers 2 --hidden-size 128 --ffn-hidden-size 512 \
  --num-attention-heads 4 --seq-length 64 --vocab-size 4096 \
  --train-iters 50 \
  --failure-events 1 \
  --failure-replica random \
  --replica-closure-mode strict \
  --timeout-seconds 900 \
  --master-port 64500 \
  --sync-dir /tmp/ftccl_hsdp_1222/sync \
  --log-dir /tmp/ftccl_hsdp_1222/ranks
```

`random` 使用 `random.SystemRandom`。middleware 只在 global/HSDP communicator warmup、至少一个完整 iteration 快照和 active-rank barrier 全部就绪后发布 `recovery_armed`。supervisor 先执行 SIGKILL，确认 victims 退出后再发布 trigger。

## 全排列压力测试命令

```bash
cd /path/to/ftccl/ftccl_midware_dcu

python3 experiments/run_megatron_hsdp_stress_matrix.py \
  --phase small \
  --results-dir /tmp/ftccl_hsdp_stress_20260621 \
  --start-port 63000 \
  --resume

python3 experiments/run_megatron_hsdp_stress_matrix.py \
  --phase large \
  --results-dir /tmp/ftccl_hsdp_stress_20260621 \
  --start-port 64000 \
  --resume
```

`--resume` 只跳过 `summary.jsonl` 中已成功的 run，失败 run 使用新 retry 目录重跑，不覆盖原日志。

## 小模型矩阵

小模型统一配置：

```text
layers=2 hidden=128 ffn=512 heads=4 seq=64 vocab=4096
world=8 micro_batch=1 bf16=true num_experts=4 (EP>1)
```

| 配置 | inner | outer | 恢复测试 | 必要参数 | 结果 |
|---|---:|---:|---|---|---|
| `1111` | 2 | 4 | 5 runs x 3 faults | - | PASS |
| `2111` | 2 | 2 | 5 x 1 | - | PASS |
| `1211` | 2 | 2 | 5 x 1 | `--untie... --use-tp-pp-dp-mapping` | PASS |
| `1121` | 4 | 2 | 5 x 1 | - | PASS |
| `2211` | 1 | 2 | 5 x 1 | `--untie... --use-tp-pp-dp-mapping` | PASS |
| `2121` | 2 | 2 | 5 x 1 | - | PASS |
| `1221` | 2 | 2 | 5 x 1 | `--untie-embeddings-and-output-weights` | PASS |
| `2221` | 1 | 2 | no-kill 20 + 50 iters | `--untie...`，CP 场景不启用 mapping | PASS |
| `1112` | 4 | 2 | 3 strict + 2 expand | `--num-experts 4` | PASS |
| `2112` | 2 | 2 | 3 strict + 2 expand | `--num-experts 4 --sequence-parallel` | PASS |
| `1212` | 2 | 2 | 3 strict + 2 expand | `--num-experts 4 --untie...` | PASS |
| `1122` | 4 | 2 | 3 strict + 2 expand | `--num-experts 4` | PASS |
| `2212` | 2 | 1 | no-kill 20 + 50 iters | `--num-experts 4 --sequence-parallel --untie...` | PASS |
| `2122` | 2 | 2 | 3 strict + 2 expand | `--num-experts 4 --sequence-parallel` | PASS |
| `1222` | 2 | 2 | 3 strict + 2 expand | `--num-experts 4 --untie...` | PASS |
| `2222` | 2 | 1 | no-kill 20 + 50 iters | `--num-experts 4 --sequence-parallel --untie...` | PASS |

`2221`、`2212`、`2222` 在 8 GPU 下 shrink 后无法继续满足 dense 或 expert model-parallel 整除，因此只报告 no-kill，不伪造恢复结果。

## 较大模型代表实验

较大模型配置：

```text
layers=8 hidden=768 ffn=3072 heads=12 seq=512 vocab=4096
```

| 配置 | 模式 | 故障 | 结果 |
|---|---|---:|---|
| `2211` | real-kill | 1 | PASS |
| `2122+SP` | strict real-kill | 1 | PASS |
| `1222` | strict real-kill | 1 | PASS |
| `2222+SP` | no-kill | 0 | PASS |

## 2026-06-21 实验结果

`/tmp/ftccl_hsdp_stress_20260621/summary.jsonl` 的汇总：

```text
总 run 数:                 88
成功 run 数:              88
小模型 run:               84 / 84
较大模型 run:             4 / 4
real-kill recovery runs:      68
完整 replica 故障次数:       78
恢复延迟:                  2.802494 - 9.008183 s
平均恢复延迟:             5.726182 s
随机 kill delay:             0.019539 - 10.686871 s
单 GPU 峰值显存:            5350 MiB
```

验收条件均满足：

- victims exit code 为 `-9`，survivors exit code 为 `0`。
- logical replica 由 middleware 解析为 physical ranks。
- 恢复日志包含 communicator interrupt、global bypass、PG rebuild、model/optimizer/scheduler/RNG restore、rerun reset 和 dataloader rebuild。
- 故障 iteration 从最后完整快照重跑，最终达到 target iteration。
- `1111` 每次连续恢复 `8 -> 6 -> 4 -> 2`。
- world=16 topology tests 验证非平凡 strict 拒绝和 expand 最小共同闭包。8 GPU real-kill 中 closure=requested，不宣称验证了非平凡扩张训练。

## 本轮有限修正

- `2221` 移除 `--use-tp-pp-dp-mapping`：Megatron 官方在 `CP>1` 且 dense/expert DP 尺寸不同时拒绝该 rank order。
- HSDP 训练恢复后在 `atexit` 清空 bound communicator，再销毁 model-parallel/default PG，避免重建 PG 在 Python/CUDA 析构阶段偶发 `SIGSEGV`。
- 清理不在 `train()` 返回前执行，因为 Megatron `pretrain()` epilogue 仍会使用 default PG barrier。

## 最终回归

```text
py_compile:                              PASS
HSDP/DP Python tests:                    71 passed
middleware CMake build:                  PASS
DP normal smoke:                         PASS
DP single-rank bypass smoke:             PASS
host preflight / kernel CCL-D smoke:     PASS
DP Megatron middleware demo:             PASS
DP Megatron real-kill:                   PASS
git diff --check:                        PASS
/workspace/fccl source changes:          none
/workspace/Megatron-LM source changes:   none
```

`/workspace/Megatron-LM` 仍有两个历史未跟踪的 `examples/llama` 脚本，本轮未修改、未删除。
