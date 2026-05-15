# Survivor Collective Experiments: 

目标是在当前 survivor-only Ring AllReduce 能力基础上，把覆盖面扩展到更多 collective、更多 NCCL 拓扑算法。

## 1. 当前能力

当前仓库已经有一个实验性路径，可以在一个 parent communicator 中有一个 rank 被
`SIGKILL` 后，让剩余 survivor ranks 继续在旧的 `parent_comm` 上跑 Ring
`ncclAllReduce`。

已支持的场景：

- 所有原始 rank 先用 `ncclCommInitRank()` 创建同一个 `parent_comm`。
- 指定一个 `kill_rank`。
- survivor ranks 调用：
  - `ncclCommPrepareSurvivorAllReduce(parent, survivorCount, survivorRanks)`
  - `ncclCommActivateSurvivorAllReduce(parent, survivorCount, survivorRanks)`
- activation 之后，survivor ranks 直接调用普通 `ncclAllReduce(..., parent, stream)`。
- 当前实验默认固定：
  - `NCCL_ALGO=RING`
  - `NCCL_PROTO=SIMPLE`
  - `NCCL_COLLNET_ENABLE=0`
  - datatype/op 为 `ncclInt` + `ncclSum`
  - 一个失败 rank，survivor 数量为 `nranks - 1`

当前入口文件：

- 实验程序：`exp/survivor_collective_ring/survivor_parent_native_allreduce_after_kill.cu`
- 运行脚本：`exp/survivor_collective_ring/run_survivor_parent_native_allreduce_after_kill.sh`
- 实验 API 声明：`src/nccl.h.in`
- 实验 API 实现：`src/init.cc`
- 相关P2P mask/setup 机制：`src/transport.cc`, `src/include/comm.h`,
  `src/include/transport.h`

复现命令：

```bash
./exp/survivor_collective_ring/run_survivor_parent_native_allreduce_after_kill.sh \
  --np 4 \
  --kill-rank 1 \
  --iters 5 \
  --count 1024 \
  --nccl-home "$(pwd)/build"
```

预期脚本输出类似：

```text
result: PASS_FORCE_CLEANUP
record: exp/survivor_collective_ring/runs/<timestamp>_survivor_parent_native_allreduce_after_kill/result.md
```

`PASS_FORCE_CLEANUP` 是当前 harness 的正常成功形态：survivors 已经全部完成并输出
正确结果后，脚本主动清理还在等待的 `mpirun` 进程组。

## 2. 当前实现是怎么工作的

### 2.1 两阶段 API

当前有两个实验性 API：

```c
ncclResult_t ncclCommPrepareSurvivorAllReduce(
    ncclComm_t comm, int survivorCount, const int* survivorRanks);

ncclResult_t ncclCommActivateSurvivorAllReduce(
    ncclComm_t comm, int survivorCount, const int* survivorRanks);
```

它们的职责必须分开：

- `prepare`：只负责补齐 survivor ring 需要的新 P2P transport 连接。
- `activate`：只在 P2P 连接准备好后，修改旧 `parent_comm` 的 survivor-only
  视图，让后续 Ring kernel 按 survivor ring 执行。


### 2.2 survivor rank 映射

实验程序使用 parent rank 作为稳定 ID，survivor index 是压缩后的本地逻辑 rank：

```text
parent ranks:    0 1 2 3
kill_rank:         1
survivorRanks:  0 2 3
survivor index: 0 1 2
```

对每个 survivor rank：

```text
prev = survivorRanks[(survivorIndex + survivorCount - 1) % survivorCount]
next = survivorRanks[(survivorIndex + 1) % survivorCount]
```

`prev` 和 `next` 仍然是 parent-rank 编号，因为 `comm->channels[c].peers[]`、
`peerInfo[]`、bootstrap peer ID 都仍然以 parent rank 为索引。

### 2.3 prepare 阶段只设置 survivor ring 的 P2P mask

`comm->connectSend` 和 `comm->connectRecv` 是每个 peer 一个 `uint64_t` mask，
每一 bit 对应一个 channel。字段在 `src/include/comm.h`：

```c
uint64_t* connectSend;
uint64_t* connectRecv;
```

`ncclTransportP2pConnect(comm, c, ..., &prev, ..., &next, 0)` 做的事情是：

- 如果 `prev` 不是自己、不是 `-1`、没有越界、还没 connected，就给
  `connectRecv[prev]` 置上 channel bit。
- 如果 `next` 不是自己、不是 `-1`、没有越界、还没 connected，就给
  `connectSend[next]` 置上 channel bit。

当前 `ncclCommPrepareSurvivorAllReduce()` 对每个 channel 只把 survivor ring 的
`prev/next` 加入 mask，然后调用：

```c
ncclTransportP2pSetup(comm, &comm->graphs[NCCL_ALGO_RING], 0);
```

关键点：prepare 阶段仍然保留 `comm->nRanks` 为 parent communicator 的 rank 数量。
`ncclTransportP2pSetup()` 会按 parent rank 空间遍历可能的 peers，但只有 mask 非零的
peer 才会进入 bootstrap send/recv 和 transport setup。由于 failed rank 没有被任何
survivor edge 选中，所以它不会被 bootstrap 联系。

setup 完成后，`ncclTransportP2pSetup()` 会清空这次使用的 `connectSend/Recv` mask。

### 2.4 activate 阶段修改 parent communicator 视图

当前 activation 在 survivor ranks 上做以下修改：

- `comm->nRanks = survivorCount`
- 对每个 channel 修改：
  - `comm->channels[c].ring.prev = prev`
  - `comm->channels[c].ring.next = next`
  - `comm->channels[c].ring.index = survivorIndex`
- 把 `devComm->nRanks` 拷到 device。
- 把每个 `devChannels[c].ring` 拷到 device。

因此后续 Ring AllReduce kernel 会看到一个 survivor-only ring。

需要特别注意：扩展到更多 collective 和拓扑时，不能假设只改 ring 字段就够了。
有些路径可能会读取 `comm->rank`、`devComm->rank`、tree 字段、rank mapping、root
mapping、PAT schedule、CollNet/NVLS 字段或 graph 元数据。每扩展一个算法，都要做
一次 host/device communicator 字段审计。

## 4. 已知限制

这些限制不是 bug，而是后续实验扩展必须逐项打掉的边界。

- 只验证了 Ring `ncclAllReduce`。
- 只验证了一个 failed rank。
- survivor 集合固定为删除一个 rank 后的 parent-rank 顺序，没有测试任意 survivor
  子集和任意 survivor ring 顺序。
- 当前脚本默认只覆盖 `SIMPLE` protocol。
- 没有覆盖 `LL`/`LL128`、不同 count 阈值、不同 datatype/op。
- 没有覆盖 `ncclBroadcast`, `ncclReduce`, `ncclAllGather`,
  `ncclReduceScatter`, grouped collectives 或 point-to-point API。
- 没有覆盖 Tree、PAT、NVLS、CollNet Chain/Direct。
- MPI communicator 在 rank 被 kill 后可能处于异常状态，因此实验同步用文件 marker，
  不要在 kill 后依赖 MPI collectives。

## 5. 接下来要做什么

### 5.1 第一阶段：复现和固化 baseline

先不要改核心 NCCL 代码。你先搭建好环境，先跑出一组稳定 baseline。


### 5.2 第二阶段：把实验搞懂做什么

读懂源代码的含义

### 5.3 第三阶段：覆盖更多 Ring collective

优先扩展仍然使用 Ring 拓扑的 collective，因为它们最接近当前实现。

建议顺序：

1. `ncclAllReduce`
2. `ncclReduceScatter`
3. `ncclAllGather`
4. `ncclBroadcast`
5. `ncclReduce`

每个 collective 都要做 reference checker：

- AllReduce：每个元素等于所有 survivor input 的 reduce 结果。
- ReduceScatter：每个 rank 只检查自己那段 scatter 输出。
- AllGather：每个 rank 检查所有 survivor input 是否按 survivor order 聚合。
- Broadcast：root 必须是 survivor；所有 survivor 输出等于 survivor root input。
- Reduce：root 必须是 survivor；只有 root 检查 reduce 输出，非 root 检查 API 不
  hang 且 async error 为 success。

root-based collective 的重要问题：

- public API 的 `root` 参数使用的是 communicator rank 语义。
- 当前 survivor 实验里 parent rank 和 survivor index 不是同一个空间。
- 必须明确实验参数中的 root 是 parent rank 还是 survivor index，并在调用 NCCL
  前转换成 NCCL 当前视图实际需要的 rank。

这部分不要靠猜。用 `kill_rank=0`, `kill_rank=middle`, `kill_rank=last` 分别测，
特别关注 parent rank 大于等于 `survivorCount` 的 survivor。

### 5.4 第四阶段：Tree 拓扑

Ring 成功后再扩展 Tree。

需要新增一个 survivor topology builder，输入是：

```text
parentNRanks
survivorCount
survivorRanks[]     // survivor index -> parent rank
parentToSurvivor[]  // parent rank -> survivor index, failed rank 为 -1
algo
channel count
```

输出是每个 channel 的 parent-rank adjacency：

```text
Ring:
  recv peers: prev
  send peers: next

Tree:
  down peers: children[]
  up peer: parent
```

Tree 方向可以参考 `src/transport/generic.cc`：

- `ncclTransportTreeConnect()` 对 `channel->tree.down` 和 `channel->tree.up`
  分两次设置 P2P connect mask。
- `ncclTransportPatConnect()` 按 `mask <<= 1` 的 round 连接不同 peer。

扩展 Tree 时要做两件事：

1. `prepare`：按 survivor topology 设置 survivor-only P2P masks，然后调用
   `ncclTransportP2pSetup()`。
2. `activate`：把 host/device 的 tree 或 PAT 相关视图改成 survivor-only。

这一步最容易漏 device-side 字段。每次改完要检查：

- host `comm->channels[c].tree` 或相关字段。
- device `devChannels[c].tree` 或相关字段。
- `devComm->nRanks`。
- 如果某路径读取 rank，要确认 `comm->rank` 和 `devComm->rank` 是否需要同步切成
  survivor index。
- graph/channel 初始化状态，例如 `comm->initAlgoChannels[algo]`。
。

## 6. 实验要求
实验代码放在exp下，只验证正确性，代码规范不做要求
修改nccl源码一定要注意规范，最好记录文档，方便给我交接
注意记录实验结果，AI会撒谎，注意人工review验证

## 7. 2026-05-15 Survivor Ring 源码修改记录

本节只记录 NCCL 源码改动。每次源码修改单独记录，实验过程和完整输出记录在：

```text
exp/survivor_collective_ring/runs/experiment_log.md
```

### 7.1 源码修改一：新增通用 Survivor Ring API

修改文件：

```text
src/nccl.h.in
src/init.cc
```

修改内容：

新增通用 API：

```c
ncclCommPrepareSurvivorRing(comm, survivorCount, survivorRanks);
ncclCommActivateSurvivorRing(comm, survivorCount, survivorRanks);
```

保留旧 API 作为兼容 wrapper：

```c
ncclCommPrepareSurvivorAllReduce(comm, survivorCount, survivorRanks);
ncclCommActivateSurvivorAllReduce(comm, survivorCount, survivorRanks);
```

旧 API 内部转调新 API：

```c
ncclCommPrepareSurvivorAllReduce(...)
  -> ncclCommPrepareSurvivorRing(...)

ncclCommActivateSurvivorAllReduce(...)
  -> ncclCommActivateSurvivorRing(...)
```

修改原因：

原接口名带 `AllReduce`，但后续实验要覆盖 `ReduceScatter`、`AllGather`、
`Broadcast`、`Reduce` 等 Ring collective。继续使用 AllReduce 命名会误导后续
开发者，以为该逻辑只服务 AllReduce。因此新增通用 Survivor Ring API，旧接口只为
兼容已有 AllReduce 实验保留。

验证结果：

原 AllReduce 实验在新 API wrapper 下回归通过：

```text
exp/survivor_collective_ring/runs/20260515T021849Z_survivor_parent_native_allreduce_after_kill
result: PASS_FORCE_CLEANUP
```

### 7.2 源码修改二：Activate 时更新 Ring userRanks

修改文件：

```text
src/init.cc
```

触发实验：

```text
ncclReduceScatter survivor ring 实验
```

失败现象：

AllReduce 可以通过，但 ReduceScatter 不能稳定通过，表现为结果 mismatch 或通信
timeout。原因是 ReduceScatter 不只依赖 `nRanks / prev / next / index`，还会读取
`ring.userRanks` 来判断 send buffer 中每个 segment 属于哪个 rank。

修改前的问题：

旧 activation 只更新了：

```text
comm->nRanks
comm->channels[c].ring.prev
comm->channels[c].ring.next
comm->channels[c].ring.index
comm->devComm->nRanks
devChannels[c].ring
```

但是没有更新：

```text
comm->channels[c].ring.userRanks
comm->channels[c].devRingUserRanks
```

这样 ReduceScatter kernel 仍可能按 parent communicator 的旧 rank 顺序解释数据段。

修改内容：

新增 helper：

```c
ncclCommSetSurvivorRingUserRanks(comm, parentNRanks, survivorCount, survivorIndex)
```

在 `ncclCommActivateSurvivorRing()` 中设置 host ring：

```c
ring->userRanks[i] = (survivorIndex + i) % survivorCount;
```

同时把新的 `ring.userRanks` 拷到 device 侧：

```c
cudaMemcpyAsync(comm->channels[c].devRingUserRanks,
                ring.userRanks,
                survivorCount * sizeof(int),
                cudaMemcpyHostToDevice,
                deviceStream);
```

然后再拷贝 `devChannels[c].ring`，并让 device ring 使用
`comm->channels[c].devRingUserRanks`。

保留不变的点：

`ring.prev` / `ring.next` 仍然使用 parent rank，因为 transport peer 表仍然按
parent rank 索引。

验证结果：

ReduceScatter 修复后通过：

```text
exp/survivor_collective_ring/runs/20260515T012146Z_survivor_parent_native_reducescatter_after_kill
result: PASS_FORCE_CLEANUP
```

后续在 `devComm->rank` 修改后也做了回归，通过：

```text
exp/survivor_collective_ring/runs/20260515T021906Z_survivor_parent_native_reducescatter_after_kill
result: PASS_FORCE_CLEANUP
```

### 7.3 源码修改三：Activate 时更新 device 侧 devComm->rank

修改文件：

```text
src/init.cc
```

触发实验：

```text
ncclReduce survivor ring 实验
```

失败现象：

第一次 Reduce 实验失败：

```text
exp/survivor_collective_ring/runs/20260515T021108Z_survivor_parent_native_reduce_after_kill
result: FAIL
```

具体表现：

- prepare 成功。
- activate 成功。
- 非 root survivor rank 返回成功。
- root parent rank `3` 在 `ncclReduce` 中 timeout。

源码原因：

`src/device/reduce.h` 的 Ring Reduce kernel 会比较：

```c
ncclShmem.comm.rank == work->root
```

实验代码已经把 root 从 parent rank 转成 survivor index 后传入 NCCL。例如：

```text
kill_rank = 1
survivors = [0, 2, 3]
root parent rank = 3
root survivor index = 2
```

此时 `work->root = 2`。但是修改前 device 侧 `ncclShmem.comm.rank` 仍然是 parent
rank `3`，导致真正的 root 没有进入 root 分支，最终 timeout。

修改内容：

在 `ncclCommActivateSurvivorRing()` 中，除了更新 `devComm->nRanks`，还同步更新
device 侧 rank：

```c
cudaMemcpyAsync(&comm->devComm->rank,
                &survivorIndex,
                sizeof(int),
                cudaMemcpyHostToDevice,
                deviceStream);
```

重要限制：

这里只改 device 侧：

```text
comm->devComm->rank = survivorIndex
```

不改 host 侧：

```text
comm->rank
```

原因是 host 侧 peer/transport 元数据仍按 parent rank 建立和索引。直接修改
`comm->rank` 可能让 host 侧后续逻辑用 survivor index 去索引 parent-rank peer
表，风险更大。

验证结果：

Reduce 修复后通过：

```text
exp/survivor_collective_ring/runs/20260515T021709Z_survivor_parent_native_reduce_after_kill
result: PASS_FORCE_CLEANUP
```

修改 `devComm->rank` 后做过回归，以下实验均通过：

```text
AllReduce      PASS_FORCE_CLEANUP
ReduceScatter  PASS_FORCE_CLEANUP
AllGather      PASS_FORCE_CLEANUP
Broadcast      PASS_FORCE_CLEANUP
Reduce         PASS_FORCE_CLEANUP
```

### 7.4 源码修改四：Prepare/Activate 时增加 survivor Tree 视图

修改文件：

```text
src/init.cc
```

触发实验：

```text
NCCL_ALGO=TREE 的 ncclAllReduce baseline 实验
```

失败现象：

修改前 Tree AllReduce 实验失败：

```text
exp/survivor_collective_ring/runs/20260515T045010Z_survivor_parent_native_allreduce_after_kill
result: FAIL
```

具体表现：

- prepare 成功。
- activate 成功。
- 进入 `ncclAllReduce` 后 rank 0 / rank 2 报
  `remote process exited or there was a network error`。
- rank 3 残留卡住。

源码原因：

原 survivor activation 只更新 Ring 字段：

```text
ring.prev
ring.next
ring.index
ring.userRanks
devRingUserRanks
devComm->rank
```

但 `NCCL_ALGO=TREE` 的 AllReduce kernel 使用的是：

```text
channel->tree.up
channel->tree.down[]
devChannels[c].tree
```

同时 Tree transport 需要按 `tree.up/down[]` 建立 P2P 连接。只更新 Ring 字段无法
让 Tree kernel 看到 survivor-only 拓扑。

修改内容：

在 `ncclCommPrepareSurvivorRing()` 中，为 survivor ranks 构造一棵简单线性 Tree：

```text
survivor index 0 作为 Tree root
tree.up = previous survivor parent rank，root 为 -1
tree.down[0] = next survivor parent rank，leaf 为 -1
tree.down[1..] = -1
```

并按 Tree 的连接方向补 P2P connect mask：

```c
ncclTransportP2pConnect(comm, c, NCCL_MAX_TREE_ARITY, treeDown, 1, &treeUp, 0);
ncclTransportP2pConnect(comm, c, 1, &treeUp, NCCL_MAX_TREE_ARITY, treeDown, 0);
ncclTransportP2pSetup(comm, &comm->graphs[NCCL_ALGO_TREE], 0);
comm->initAlgoChannels[NCCL_ALGO_TREE] = true;
```

在 `ncclCommActivateSurvivorRing()` 中更新 host/device Tree 字段：

```c
comm->channels[c].tree.up = treeUp;
comm->channels[c].tree.down[i] = treeDown[i];
comm->channels[c].tree.depth = survivorCount;

cudaMemcpyAsync(&devChannels[c].tree,
                &comm->channels[c].tree,
                sizeof(comm->channels[c].tree),
                cudaMemcpyHostToDevice,
                deviceStream);
```

重要限制：

当前 Tree 只是最小线性拓扑，目的是先打通 `NCCL_ALGO=TREE + AllReduce`。它不是
性能最优 Tree，也还没有覆盖任意 survivor 子集、任意 Tree 形状或其他 Tree
collective。

验证结果：

修改后 Tree AllReduce 通过：

```text
exp/survivor_collective_ring/runs/20260515T052451Z_survivor_parent_native_allreduce_after_kill
result: PASS_FORCE_CLEANUP
```

### 7.5 源码修改五：通用 API 从 SurvivorRing 改名为 SurvivorTopo

修改文件：

```text
src/nccl.h.in
src/init.cc
```

修改原因：

前面的实现已经不只是更新 Ring 字段。为了支持 `NCCL_ALGO=TREE`，prepare 阶段还会为
survivor ranks 建立 Tree 连接，activate 阶段也会更新 host/device 的 Tree 字段。
继续把通用入口叫 `SurvivorRing` 容易误导后续接手的人，以为这个 API 只服务 Ring
算法。因此把正式通用入口改成 `SurvivorTopo`。

新增正式 API：

```c
ncclResult_t ncclCommPrepareSurvivorTopo(ncclComm_t comm,
                                         int survivorCount,
                                         const int* survivorRanks);

ncclResult_t ncclCommActivateSurvivorTopo(ncclComm_t comm,
                                          int survivorCount,
                                          const int* survivorRanks);
```

`src/nccl.h.in` 中同步增加了 `pncclCommPrepareSurvivorTopo` 和
`pncclCommActivateSurvivorTopo` 声明。

`src/init.cc` 中同步增加：

```c
NCCL_API(ncclResult_t, ncclCommPrepareSurvivorTopo,
         ncclComm_t comm, int survivorCount, const int* survivorRanks);

NCCL_API(ncclResult_t, ncclCommActivateSurvivorTopo,
         ncclComm_t comm, int survivorCount, const int* survivorRanks);
```

原来的实现主体改名为：

```c
ncclCommPrepareSurvivorTopo(...)
ncclCommActivateSurvivorTopo(...)
```

兼容入口保留，不删除旧实验能用的 API：

```c
ncclCommPrepareSurvivorRing(...) {
  return ncclCommPrepareSurvivorTopo(...);
}

ncclCommActivateSurvivorRing(...) {
  return ncclCommActivateSurvivorTopo(...);
}

ncclCommPrepareSurvivorAllReduce(...) {
  return ncclCommPrepareSurvivorTopo(...);
}

ncclCommActivateSurvivorAllReduce(...) {
  return ncclCommActivateSurvivorTopo(...);
}
```

这次只改 API 名称和 wrapper 关系，不改变 survivor topology 的核心逻辑：

- `comm->nRanks` 仍在 activate 后改成 `survivorCount`。
- `comm->devComm->rank` 仍写入 `survivorIndex`。
- Ring 的 `prev/next/index/userRanks` 仍按 survivor order 更新。
- Tree 的 `up/down/depth` 仍按线性 survivor Tree 更新。

验证结果：

```text
make -j src.build BUILDDIR=build_glibc235
result: PASS

默认 AllReduce:
exp/survivor_collective_ring/runs/20260515T055907Z_survivor_parent_native_allreduce_after_kill
result: PASS_FORCE_CLEANUP

NCCL_ALGO=TREE AllReduce:
exp/survivor_collective_ring/runs/20260515T055929Z_survivor_parent_native_allreduce_after_kill
result: PASS_FORCE_CLEANUP
```

### 7.6 源码修改六：增加 Broadcast 的 TREE 路径

修改文件：

```text
src/device/broadcast.h
src/device/generate.py
src/graph/tuning.cc
```

修改原因：

`Broadcast` 从通信模式上适合 Tree，但原始源码里普通 `Broadcast` 只走 `RING`：

```text
src/device/generate.py: Broadcast 只包含 RING
src/graph/tuning.cc: Broadcast/Reduce 对非 RING 直接 continue
```

因此实验中强制：

```text
NCCL_ALGO=TREE
NCCL_PROTO=SIMPLE
```

会在 `ncclBroadcast` 入队阶段失败，错误是没有可用 algorithm/protocol，不会进入
真正的数据传输。

修改内容一：

在 `src/device/broadcast.h` 中增加 `runTree()`，使用当前 channel 的
`ncclShmem.channel.tree` 做 TreeDown broadcast：

```text
tree.up == -1:
  当前 rank 是 Tree root，从 sendbuff 发送；sendbuff != recvbuff 时同时拷贝到 recvbuff

tree.down[0] == -1:
  当前 rank 是 leaf，只从 parent 接收

其他 rank:
  从 parent 接收，并继续向 children 发送
```

新增的 kernel specialization：

```c
RunWorkColl<ncclFuncBroadcast, T, RedOp, NCCL_ALGO_TREE, NCCL_PROTO_SIMPLE>
RunWorkColl<ncclFuncBroadcast, T, RedOp, NCCL_ALGO_TREE, NCCL_PROTO_LL>
RunWorkColl<ncclFuncBroadcast, T, RedOp, NCCL_ALGO_TREE, NCCL_PROTO_LL128>
```

修改内容二：

在 `src/device/generate.py` 中把 `Broadcast` 的算法列表从：

```python
"Broadcast": ["RING"]
```

改为：

```python
"Broadcast": ["TREE", "RING"]
```

这样生成的 device table 里会包含 Broadcast TREE 的函数项。

修改内容三：

在 `src/graph/tuning.cc` 中放开 Broadcast 的 TREE 算法选择。原逻辑是：

```c
if ((coll == ncclFuncBroadcast || coll == ncclFuncReduce) && a != NCCL_ALGO_RING) continue;
```

改为：

```c
if (coll == ncclFuncBroadcast && a != NCCL_ALGO_RING && a != NCCL_ALGO_TREE) continue;
if (coll == ncclFuncReduce && a != NCCL_ALGO_RING) continue;
```

当前限制：

本次 survivor Tree 仍然是线性 Tree，并且 root 是 survivor index 0。因此这次验证先覆盖
`root_rank = 0` 的 baseline。后续如果要支持任意 survivor root，需要在 activate 阶段
按 collective root 重新组织 Tree，或者新增 root-aware 的 survivor topology 激活逻辑。

验证结果：

```text
make -j src.build BUILDDIR=build_glibc235
result: PASS

NCCL_ALGO=TREE NCCL_PROTO=SIMPLE Broadcast:
np = 4
kill_rank = 1
root_rank = 0
count = 1024
iters = 2
run_dir = exp/survivor_collective_ring/runs/20260515T065255Z_survivor_parent_native_broadcast_after_kill
result: PASS_FORCE_CLEANUP
```
