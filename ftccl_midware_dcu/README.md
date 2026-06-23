# FTCCl Middleware DCU/RCCL Port

This directory is the DCU/RCCL port of `../ftccl_midware`. It keeps the
original LD_PRELOAD middleware design, but builds against the modified RCCL in
`../custom-rccl-dtk-26.04`.

## What Changed For DCU

The important migration points are:

- Build system uses CXX only and expects `CXX=hipcc`; it no longer enables
  CMake CUDA language or `nvcc`.
- Middleware source is now `src/ftccl_midware.cpp` and includes
  `hip/hip_runtime.h` instead of CUDA headers.
- Stream types follow RCCL headers: intercepted `nccl*` ABI still uses NCCL
  symbol names, but stream arguments are `hipStream_t`.
- The smoke test is now `tests/ftccl_allreduce_smoke.cpp` and uses HIP runtime
  APIs.
- Default communication library path is
  `/public/home/scnethpc26107/sdr/ftccl/custom-rccl-dtk-26.04/build`.
- Link libraries are `rccl`, `amdhip64`, `dl`, and `pthread` instead of
  `nccl`/`cudart`.
- Precision scope is DCU-oriented: BF16 is the primary Megatron precision path.
  FP8 is not treated as supported in this port.
- Control/probe files are published with `fsync`, and rank marker waits scan the
  sync directory. This avoids the shared-filesystem visibility issue observed
  during two-node DCU tests.
- `prepare`/`activate` file barriers are disabled by default on DCU. The RCCL
  survivor prepare/activate path performs the required communication setup; the
  extra file barrier can be re-enabled with `FTCCL_BYPASS_FILE_BARRIER=1` if a
  specific single-node test needs it.

The Python patch layer remains mostly unchanged because PyTorch's RCCL backend
still exposes NCCL-compatible names (`ProcessGroupNCCL`, `backend="nccl"`, and
`nccl*` C ABI symbols).

## Dependency Assumption

This middleware requires the modified RCCL library that contains:

- `ncclCommPrepareSurvivorTopo`
- `ncclCommActivateSurvivorTopo`
- `ncclCommCcldGetMetrics`
- `ncclCommCcldResetMetrics`

Current expected RCCL path:

```bash
/public/home/scnethpc26107/sdr/ftccl/custom-rccl-dtk-26.04/build
```

## Build

Run on a node where compilation is allowed:

```bash
cd /public/home/scnethpc26107/sdr/ftccl/ftccl_midware_dcu
module load compiler/dtk/26.04

mkdir -p build
cd build
CXX=hipcc cmake .. \
  -DFTCCl_RCCL_HOME=/public/home/scnethpc26107/sdr/ftccl/custom-rccl-dtk-26.04/build
make -j 32
```

If DTK is not under `/opt/dtk`, pass `-DDTK_HOME=/path/to/dtk`.

Build outputs:

```text
build/libftccl_midware.so
build/ftccl_allreduce_smoke
```

## Runtime Environment

For Megatron/PyTorch runs, source:

```bash
cd /public/home/scnethpc26107/sdr/ftccl/ftccl_midware_dcu
source scripts/megatron_env.sh
```

Important variables set by the script:

```bash
FTCCL_HOME=/public/home/scnethpc26107/sdr/ftccl/custom-rccl-dtk-26.04/build
LD_LIBRARY_PATH=${FTCCL_HOME}:...
LD_PRELOAD=/public/home/scnethpc26107/sdr/ftccl/ftccl_midware_dcu/build/libftccl_midware.so
PYTHONPATH=/public/home/scnethpc26107/sdr/ftccl/ftccl_midware_dcu/python:...
NCCL_ALGO=Ring
NCCL_PROTO=SIMPLE
NCCL_CCLD_ENABLE=1
NCCL_COLLNET_ENABLE=0
NCCL_NET_PLUGIN=shca
RCCL_SDMA_COPY_ENABLE=0
```

The symbol names stay `nccl*` because RCCL exposes NCCL-compatible APIs.

## Precision Scope

For the current DCU environment, the intended training precision is BF16. The
middleware does not rewrite tensor data types; it forwards the `ncclDataType_t`
provided by PyTorch/RCCL. Therefore BF16 support depends on the upper framework
using BF16 tensors and the modified RCCL library supporting `ncclBfloat16`.

FP8 is intentionally out of scope for this DCU middleware version. Do not
describe this port as FP8-capable unless the full DTK/RCCL/PyTorch stack is
validated separately. The copied NV Megatron notes may mention FP8-related
configuration names, but those are not part of the supported DCU path here.

## Smoke Test

The smoke script is kept for quick functional checks. It is an explicit
`mpirun --hostfile ...` launcher and does not compile anything. The smoke binary
uses float32 buffers only; it validates interposition, RCCL linkage, and bypass
control flow, not Megatron BF16 numerics.

Scale and placement come only from the hostfile. Every active line must include
`slots=N`. The script sums all slots to compute `-np` and uses
`--map-by ppr:N:node --bind-to none --nooversubscribe`, so ranks are distributed
across the listed nodes instead of being packed onto one node.

Example 4-node hostfile for 32 ranks:

```text
h13r3n03 slots=8
h13r3n04 slots=8
h13r3n05 slots=8
h13r3n06 slots=8
```

```bash
cd /public/home/scnethpc26107/sdr/ftccl/ftccl_midware_dcu
module load compiler/dtk/26.04
module load mpi/hpcx/2.18.0/gcc-8.5.0/shca
module load app/rccl/shca_rdma_plugins/v8

bash scripts/run_smoke.sh --hostfile /path/to/hostfile
bash scripts/run_smoke.sh --hostfile /path/to/hostfile --bypass --dead-rank 3
```

The script loads DTK/MPI/RCCL plugin modules inside each remote rank. For the
verified 2-node hostfile in this repo:

```bash
cd /public/home/scnethpc26107/sdr/ftccl/ftccl_midware_dcu

bash scripts/run_smoke.sh \
  --hostfile /public/home/scnethpc26107/sdr/ftccl/custom-rccl-dtk-26.04/exp/survivor_collective_ring/hostfile

bash scripts/run_smoke.sh \
  --hostfile /public/home/scnethpc26107/sdr/ftccl/custom-rccl-dtk-26.04/exp/survivor_collective_ring/hostfile \
  --bypass \
  --dead-rank 3
```

The default sync directory is under this project:

```text
ftccl_midware_dcu/runs/smoke/sync
```

This is intentional. Do not use `/tmp` for multi-node smoke tests unless that
path is shared by all nodes.

## Lightweight Megatron Fault-Tolerance Experiment

For a fast DCU-side integration check, use the single-node Megatron supervisor:

```bash
cd /public/home/scnethpc26107/sdr/ftccl/ftccl_midware_dcu

python scripts/run_megatron_dcu_kill_iter3_5iter.py
```

The experiment launches 8 local DP ranks, uses mock data and BF16, runs 5
iterations, pauses after iteration 3, sends `SIGKILL` to rank 7, publishes an
FTCCL bypass request, then lets the 7 survivor ranks continue to the end.

Important properties:

- It uses `LD_PRELOAD=build/libftccl_midware.so` and the Python
  `sitecustomize.py` patch layer; Megatron source files are not modified.
- It is intentionally pure DP: `TP=1`, `PP=1`, `CP=1`. Do not use the Llama8B
  `TP=8` script for this rank-kill semantic test because killing a TP rank is a
  different failure mode.
- It disables PyTorch Dynamo with `TORCHDYNAMO_DISABLE=1` and disables the
  Megatron JIT fusion paths used in this smoke. This lowers performance but is
  acceptable for the 5-iteration fault-tolerance check.
- It does not use `/tmp`. Sync files and logs default to:

```text
/public/home/scnethpc26107/sdr/temp/claude-115013/ftccl_megatron_kill_iter3
```

Useful options:

```bash
python scripts/run_megatron_dcu_kill_iter3_5iter.py \
  --kill-rank 3 \
  --pause-iter 3 \
  --train-iters 5 \
  --seq-length 128 \
  --hidden-size 256 \
  --num-layers 2
```

Successful logs contain:

```text
continue_after_kill received iteration=3
activated survivor training view generation=1
dataloader rebuilt generation=1
FTCCL_MEGATRON_DCU_KILL_ITER3_PASS
```

If you need full manual control, launch your own `mpirun` with the same
verified RCCL experiment style:

```bash
mpirun \
  --hostfile /path/to/hostfile \
  --map-by ppr:8:node \
  --bind-to none \
  --mca orte_abort_on_non_zero_status 0 \
  --mca mpi_abort_on_nonzero_status 0 \
  -np 16 \
  bash -lc 'source /etc/profile; module load compiler/dtk/26.04; module load mpi/hpcx/2.18.0/gcc-8.5.0/shca; module load app/rccl/shca_rdma_plugins/v8; source /public/home/scnethpc26107/sdr/ftccl/ftccl_midware_dcu/scripts/megatron_env.sh; exec ...'
```

## Middleware Behavior

The C layer intercepts common NCCL/RCCL ABI calls:

- `ncclCommInitRank`
- `ncclCommInitRankConfig`
- `ncclGroupStart`
- `ncclGroupEnd`
- `ncclAllReduce`
- `ncclReduceScatter`
- `ncclAllGather`
- `ncclBroadcast`
- `ncclReduce`

It records parent communicator rank/world size, watches bypass control files,
and calls the modified RCCL survivor APIs when a rank is declared failed.

CCL-D support is preserved. When `NCCL_CCLD_ENABLE=1` and
`FTCCL_DETECT_CCLD_ENABLE=1`, the middleware samples
`ncclCommCcldGetMetrics` and writes those counters into probe frames for the
host-side detector.

## DCU-Specific Notes

- Keep `NCCL_PROTO=SIMPLE`; current CCL-D primitive metrics are wired for Simple
  protocol.
- Keep `NCCL_ALGO=Ring` for the bypass path. This matches the survivor ring
  topology verified in `custom-rccl-dtk-26.04/exp/survivor_collective_ring`.
- Avoid using shared-file barriers as correctness barriers across nodes. The DCU
  port only uses control files for requests/markers by default; survivor
  prepare/activate synchronization is handled by RCCL.
- If a run must depend on file markers, use a sync directory on a filesystem with
  reliable cross-node metadata visibility.

## Current Validation Status

The underlying DCU RCCL library has already been validated with:

- 2 nodes x 8 DCU = 16 ranks
- normal CCL-D allreduce: 16 CCL-D TSV files written
- bypass allreduce: rank 3 killed, 15 survivor ranks continue successfully
- combined bypass + CCL-D: rank 3 killed, 15 survivor ranks continue and write
  15 CCL-D TSV files

This middleware port has been edited for DCU and statically checked, but it has
not been compiled or executed by this assistant because compilation/GPU jobs must
be run by the user on allowed nodes.
