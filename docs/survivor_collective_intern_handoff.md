# 文档

# 一、已有内容
在 **parent communicator** 上，**1 个 rank 被 SIGKILL** 后，其余 survivor **不重建 comm**，继续调用标准 NCCL collective。

**两阶段 API**：`ncclCommPrepareSurvivorTopo`（建 survivor 子拓扑 P2P，不改 `nRanks`）→ `ncclCommActivateSurvivorTopo`（切换为 survivor 逻辑视图）。激活后直接 `ncclAllReduce(..., parent_comm, stream)` 等。

**约定**：`survivorRanks[]` = 去掉 `kill_rank` 后的全部 parent rank（升序）；`survivorIndex` = 压缩逻辑 rank（0…N-1）。Ring/Tree 邻居存 **parent rank**；`devComm->rank` 为 survivor index，**host `comm->rank` 仍为 parent rank**。

---

## 已实现

| 维度 | 内容 |
|------|------|
| **拓扑** | 每 channel：Ring 环 + Tree **线性链**（index 0 为根） |
| **Ring + SIMPLE** | AllReduce、ReduceScatter、AllGather、Broadcast、Reduce — 均已验证 |
| **Tree + SIMPLE** | AllReduce、Broadcast；Reduce  |
| **相对 NCCL** | Survivor API；Ring 字段补全；**新增** Broadcast/Reduce + TREE device 路径 |


---

## 局限（要点）

| 类别 | 说明 |
|------|------|
| **故障模型** | 仅 **单 rank** 失败；survivor 集合 **固定**（去掉一个 kill_rank 后的全集），不支持任意子集/多轮故障 |
| **Tree** | 形状固定线性链，**根恒为 survivor index 0**；Broadcast+TREE 仅验证 root=0 |
| **Reduce+TREE** | 树根与 API `root` 不一致时用两阶段凑语义，通信量偏大；仅 SIMPLE |
| **未覆盖** | PAT / NVLS / CollNet；ReduceScatter、AllGather + TREE；SendRecv、Grouped；多机/多 dtype 系统测试 |
| **调用注意** | API 的 `root` 等参数在 survivor 场景下常需 **parent rank ↔ survivor index** 转换 |

---

## 能力矩阵（速查）

```
                RING+SIMPLE    TREE+SIMPLE
AllReduce           ✓              ✓
ReduceScatter       ✓              —
AllGather           ✓              —
Broadcast           ✓         ✓（仅 root=0）
Reduce              ✓         实现✓（非原生，不启用）
────────────────────────────────────
PAT/NVLS/CollNet    —              —
多 rank 故障        —              —
任意 survivor 子集  —              —
```

# 二、代码review
1. 已经去掉旧的AllReduce接口，开发阶段记得提醒AI代码编写无需向后兼容，不然最后会出来一堆屎山1
2. 目前存在两套rank视图：transport在 parent 空间，collective 语义部分切到了 survivor 空间，但是没有明确的数据结构表示和逻辑定义，目前来看还能跑，但根据我个人经验，后期逻辑复杂度上去后，AI容易制造出好几套映射逻辑。此处建议和AI对话几轮制定一个简洁的视图逻辑和规则：1. 全局维护一套统一的 2. 只在某阶段可写，其他只读，保证原子性以及所有rank语义一致
3. tree目前是线性树，大规模下拓扑会更复杂，记得修改支持更多情况（这个也导致了tree-based reduce存在局限）
4. 我核查了一下，Broadcast原生不支持tree，目前对其进行了实现，可先保留，但不进行对比测试
5. AI写代码容易屎山，适时精简重构，防止多套逻辑入口实现混乱（目前看来还没有）


# 三、曙光移植任务

1. 熟悉曙光开发环境，可以先跑一下rccl-tests试一下
2. 将这些逻辑移植到曙光的custom-rccl（注意使用dtk-26.04分支，对应nccl 2.27）
3. 进行单独的性能测试，编写代码进行以下测试：
    - 对比对象：shrink（必须传入参数 NCCL_SHRINK_ABORT，新 comm 不会和 parent comm 共享资源）
    - 对比场景：SIGKILL掉一个rank（场景可继续参考已有实验代码）
    - 对比指标：1.SIGKILL到第一次collective结束时间（开销） 2.后续正常的collective平均时间（是否造成稳态开销）
    - 测试节点数：1、2、4、8、16、32观察可扩展性，时间不够只进行1、8、32