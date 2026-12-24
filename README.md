# <div align="center"><strong>FTCCL-das</strong></div>

[English](README.md) | [简体中文](README.zh-CN.md)

## Introduction

FTCCL-das adapts [ExaFT](https://github.com/hpdss-group/ExaFT) from the Institute of
Computing Technology, Chinese Academy of Sciences, for distributed training on Hygon HCU.
When a rank fails, a job can restart from a checkpoint, continue with fewer replicas,
or restore the failed rank on a spare device.

[CCL-D](https://github.com/hpdss-group/CCL-D) detects and locates communication faults.
ExaFT handles recovery. This repository supports Megatron-LM jobs under Slurm or
OpenMPI and includes both HCU/RCCL and CUDA/NCCL implementations.

[Requirements](#requirements) · [Installation](#installation) · [Usage](#integrating-exaft-into-an-existing-training-job) · [Recovery validation](#recovery-validation) · [Upstream Attribution](#upstream-attribution) · [Third-Party Notices](#third-party-notices)

Upstream FTCCL is now ExaFT. Rebuild the middleware from this checkout and migrate `FTCCL_*` runtime variables in older launchers to `EXAFT_*`. Update the library path to `exaft_midware_hcu/build/libexaft_midware.so` and Python imports to `exaft_megatron_patch`. The RCCL build option `FTCCL_HCU` is unchanged.

## Features

- **Three recovery paths** — framework checkpoint restart, bypass (continue
  with a smaller world size), and migration (restore the failed rank on a
  spare device), sharing one launch and validation workflow.
- **Transparent integration** — the original scheduler allocation, device
  binding, and Megatron command stay unchanged; ExaFT is enabled at the
  worker boundary through environment settings.
- **Cost-aware adaptive recovery (CAR)** — an optional policy that selects
  among checkpoint, bypass, and migration using cost measurements from the
  target workload.
- **Extensible strategies** — new recovery strategies plug in through a small
  feasibility / cost / plan interface.
- **DP and HSDP** — both data-parallel layouts share the same launch and
  recovery implementation.
- **HCU/RCCL native** — a modified RCCL backend plus a HIP/RCCL interposer
  middleware; a CUDA/NCCL implementation is included as well.

This branch includes [dynamic checkpointing](exaft_midware_hcu/experiments/dynamic_checkpoint/), [warm standby](exaft_midware_hcu/experiments/warm_standby/) and the [32-node Cluster Manager experiment](exaft_midware_hcu/experiments/cm32/README.md). Use the experiment-specific Bridge and Core versions for CM32.

## Repository structure

```text
FTCCL-das/
├── custom-rccl-dtk-26.04/      RCCL backend with ExaFT extensions
├── exaft_midware_hcu/
│   ├── src/                      HIP/RCCL native interposer
│   ├── python/
│   │   ├── hcu_megatron/         HCU Megatron compatibility layer
│   │   └── exaft_megatron_patch/  Recovery and CAR runtime
│   ├── scripts/                  Build, launch, recovery, and validation entries
│   ├── tests/                    Runtime, protocol, and launcher tests
│   └── experiments/              Recovery stress-matrix entry
├── datatest/                    Measurement and result-summary scripts
├── exaft_lib/                   CUDA/NCCL implementation
├── exaft_midware/               CUDA/NCCL middleware
├── env.sh                       HCU repository paths and ExaFT runtime defaults
├── README.md
└── README.zh-CN.md
```

The HCU implementation consists of `custom-rccl-dtk-26.04/` and
`exaft_midware_hcu/`. Megatron-LM is an external dependency and is not vendored
in this repository. Generated `build/`, `runs/`, and result directories are
ignored by Git.

## Requirements

Use an HCU software stack whose driver, DTK/HIP compiler, PyTorch, RCCL, and MPI
installations are mutually compatible. The reference environment is:

| Component | Reference configuration |
| --- | --- |
| DTK/HIP | DTK 26.04 |
| PyTorch | `2.9.0+das.opt1.dtk2604` HCU build |
| Python | 3.10 or later; reference version 3.11.9 |
| MPI | OpenMPI 5.0.3 with development headers and `mpicxx` |
| Build tools | CMake 3.18 or later, Make, Git, C++17 compiler, `hipcc`, `rocm-cmake` |
| Megatron | External HCU-compatible checkout based on Megatron Core 0.15.0 |

Activate the platform-provided HCU/DTK, Python, MPI, and network environment
before using ExaFT. Use the same absolute repository, library, and Python paths
on every worker node.

## Installation

### 1. Check out ExaFT and Megatron-LM

```bash
git clone https://github.com/HYGON-AI/FTCCL-das.git
cd FTCCL-das
export EXAFT_ROOT="$PWD"

# Use the HCU-compatible Megatron port for the target platform.
git clone --branch core_v0.15.0 --depth 1 \
  https://github.com/NVIDIA/Megatron-LM.git Megatron-LM
export MEGATRON_HOME="$EXAFT_ROOT/Megatron-LM"
```

The upstream tag is the source baseline. HCU execution requires a Megatron port
matched to the selected DTK/PyTorch stack.

### 2. Install Python dependencies

```bash
python3 -m pip install \
  'numpy<2.0.0' 'packaging>=24.2' 'setuptools>=80.0.0' \
  pybind11 einops tqdm pyyaml psutil
python3 -m pip install --no-deps --no-build-isolation -e "$MEGATRON_HOME"
```

Install the optional packages required by the selected model, tokenizer,
checkpoint backend, or repository tests:

```bash
python3 -m pip install transformers sentencepiece tiktoken
python3 -m pip install 'tensorstore!=0.1.46,!=0.1.72'
python3 -m pip install pytest
```

### 3. Build the RCCL backend and middleware

Set the platform paths and target architecture:

```bash
: "${ROCM_PATH:?Set the DTK/ROCm installation prefix}"
: "${HIP_PATH:?Set the HIP installation prefix}"
: "${GPU_TARGETS:?Set the target gfx architecture(s)}"
command -v python3 hipcc mpicxx cmake
```

Build the modified RCCL backend:

```bash
CXX="$(command -v hipcc)" CC="$(command -v hipcc)" cmake \
  -S custom-rccl-dtk-26.04 \
  -B custom-rccl-dtk-26.04/build \
  -DROCM_PATH="$ROCM_PATH" \
  -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
  -DFTCCL_HCU=ON \
  -DGPU_TARGETS="$GPU_TARGETS"

cmake --build custom-rccl-dtk-26.04/build -j "$(nproc)"
```

Build the HCU middleware against that backend:

```bash
CXX="$(command -v hipcc)" cmake \
  -S exaft_midware_hcu \
  -B exaft_midware_hcu/build \
  -DRCCL_ROOT="$EXAFT_ROOT/custom-rccl-dtk-26.04/build" \
  -DHIP_PATH="$HIP_PATH" \
  -DROCM_PATH="$ROCM_PATH"

cmake --build exaft_midware_hcu/build -j "$(nproc)"
```

The required runtime libraries are:

```text
custom-rccl-dtk-26.04/build/librccl.so
exaft_midware_hcu/build/libexaft_midware.so
```

### 4. Load the ExaFT environment

`env.sh` sets repository-local defaults for `EXAFT_ROOT`, `MEGATRON_HOME`,
`EXAFT_RCCL_HOME`, the two runtime libraries, and the required collective
settings. Every path can be overridden before sourcing it.

```bash
export MEGATRON_HOME=/absolute/path/to/megatron
source env.sh

test -r "$EXAFT_RCCL_HOME/librccl.so"
test -r "$EXAFT_MIDWARE_LIBRARY"
```

The Python compatibility packages under `exaft_midware_hcu/python/` are loaded
through `PYTHONPATH`; they do not require a separate native build.

## Integrating ExaFT into an existing training job

Keep the original scheduler allocation, device binding, network configuration,
model arguments, and Megatron command. Add ExaFT at the worker boundary:

```bash
export EXAFT_ROOT=/absolute/path/to/FTCCL-das
export MEGATRON_HOME=/absolute/path/to/megatron
source "$EXAFT_ROOT/env.sh"
export EXAFT_ENABLE=1
source "$EXAFT_ROOT/exaft_midware_hcu/scripts/megatron_env.sh"

exec python3 "$MEGATRON_HOME/pretrain_gpt.py" "$@"
```

Use the snippet in the worker script invoked by MPI or the scheduler. The
helper exports the modified RCCL library, preloads the ExaFT middleware, adds
the Python adapter, and enables the detector and recovery runtime. Set
`EXAFT_ENABLE=0` for the matching run without the Python recovery adapter.

Each job should use an independent shared control directory:

```bash
export EXAFT_BYPASS_DIR=/shared/path/to/this-job/exaft-control
```

## Recovery validation

Checkpoint, bypass, and migration validation entries are kept together under
`exaft_midware_hcu/scripts/`:

| Recovery path | Demo | End-to-end validation |
| --- | --- | --- |
| Framework checkpoint | `run_megatron_hsdp_real_kill_demo.py --recovery-strategy checkpoint` | `run_megatron_hsdp_e2e.sh --mode real-kill --recovery-strategy checkpoint` |
| Bypass | `run_megatron_hsdp_real_kill_demo.py --recovery-strategy bypass` | `run_megatron_hsdp_e2e.sh --mode real-kill --recovery-strategy bypass` |
| Migration | `run_megatron_migration_demo.py` | `run_megatron_migration_e2e.sh` |

`run_megatron_hsdp_multinode.sh` is the shared allocation and environment
launcher. It accepts either an active Slurm allocation or explicit OpenMPI
hostfiles.

### Common launch environment

Run validation from the repository root with an external Megatron checkout and
a unique output directory:

```bash
export MEGATRON_HOME=/absolute/path/to/megatron
source env.sh
export MEGATRON_SKIP_UNIFIED_MEMORY_BUILD=1
export EXAFT_TRANSFORMER_IMPL=local
export EXAFT_NORMALIZATION=RMSNorm
export EXAFT_NO_PERSIST_LAYER_NORM=1
export EXAFT_UNTIE_EMBEDDINGS_AND_OUTPUT_WEIGHTS=1
export EXAFT_GLOBAL_BATCH_SIZE=4
export EXAFT_RUN_ROOT=/shared/path/to/exaft-run
```

For an explicit allocation, create hostfiles from the resources already
assigned to the job:

```bash
export EXAFT_HOSTFILE=/path/to/training.hosts
export EXAFT_MASTER_ADDR=<rank-0-host>
export EXAFT_MASTER_PORT=<free-port>
```

Each non-comment hostfile line uses the OpenMPI form `host slots=N`. With
Slurm, omit `EXAFT_HOSTFILE`; the launcher derives the training nodes from the
active allocation.

### Checkpoint and bypass

Run a matched control and fault case. `--inner` is the optimizer shard-group
size; `--inner 1` selects DP and larger values select HSDP for topology `1111`.

```bash
# Uninterrupted control
bash exaft_midware_hcu/scripts/run_megatron_hsdp_e2e.sh \
  --mode no-kill --topology 1111 --inner 2 \
  --recovery-strategy bypass

# Bypass recovery
bash exaft_midware_hcu/scripts/run_megatron_hsdp_e2e.sh \
  --mode real-kill --topology 1111 --inner 2 \
  --recovery-strategy bypass

# Framework checkpoint recovery
bash exaft_midware_hcu/scripts/run_megatron_hsdp_e2e.sh \
  --mode real-kill --topology 1111 --inner 2 \
  --recovery-strategy checkpoint
```

The control marker is `EXAFT_HSDP_NO_KILL_PASS`; a successful recovery run
ends with `EXAFT_HSDP_REAL_KILL_PASS`. Preserve the per-rank logs and confirm a
successful post-recovery optimizer step.

For full-state checkpoint measurements, save and restore the model, optimizer,
and RNG state with fully parallel checkpoint save enabled. Keep the model,
parallelism, checkpoint path, and optimizer configuration identical between
the save and load runs.

### Migration

Migration requires a spare placement that is outside the training allocation.
For explicit hostfiles:

```bash
export EXAFT_SPARE_HOSTFILE=/path/to/spare.hosts
export EXAFT_MIGRATION_SPARE_DEVICE=0
export EXAFT_HSDP_INSTANCES=2
export EXAFT_MIGRATION_TRAIN_ITERS=12

bash exaft_midware_hcu/scripts/run_megatron_migration_e2e.sh \
  --failure-rank 3 --snapshot-iteration 3
```

The E2E entry runs a matched control followed by the fault case. Success is
reported as:

```text
EXAFT_MIGRATION_E2E_PASS exact_state=1 exact_rank_local_losses=1
```

For a Slurm allocation, migration reserves the final allocated node as the
spare. With explicit placement, `EXAFT_HOSTFILE` and
`EXAFT_SPARE_HOSTFILE` describe the training and spare resources separately.

### Direct shared launcher

The same allocation can be reused for direct validation:

```bash
bash exaft_midware_hcu/scripts/run_megatron_hsdp_multinode.sh \
  --recovery-strategy bypass --failure-events 1 --failure-replica random

bash exaft_midware_hcu/scripts/run_megatron_hsdp_multinode.sh \
  --recovery-strategy migrate --failure-rank 3
```

The principal launcher variables are:

| Variable | Purpose |
| --- | --- |
| `EXAFT_HOSTFILE` | Explicit training hostfile |
| `EXAFT_SPARE_HOSTFILE` | Explicit migration spare hostfile |
| `EXAFT_RUN_ROOT` | Shared logs, synchronization files, and results |
| `EXAFT_MASTER_ADDR`, `EXAFT_MASTER_PORT` | Rank-0 rendezvous endpoint |
| `EXAFT_HSDP_INSTANCES` | Number of optimizer replica groups |
| `EXAFT_MIGRATION_SPARE_DEVICE` | Device used by the replacement rank |

The Python demo entries expose the complete model, failure, and placement
options through `--help`.

## Cost-aware adaptive recovery

CAR is an optional middleware policy that selects checkpoint restart, bypass,
or migration using measurements from the target workload:

```bash
bash exaft_midware_hcu/scripts/run_megatron_hsdp_multinode.sh \
  --recovery-strategy migrate \
  --car-profile /path/to/measured-car-profile.json
```

The run directory records the selected strategy in `car.decision.json` and the
updated measurements in `car.profile.json`.

### Extensible recovery strategies

Strategies live in `exaft_midware_hcu/python/exaft_megatron_patch/recovery_strategies/`,
with separate modules for checkpoint, bypass, and migration. Each implements
`is_feasible(context)`, `estimate_cost(context)`, and `build_plan(context)`,
returning `Feasibility`, `CostEstimate`, and `RecoveryPlan` respectively.
The contract and `register_strategy(name, strategy)` entry are in
`recovery_strategy.py`. Register extensions at startup on the supervisor and
workers, before constructing the cost model or entering recovery.

CAR filters the registered strategies, compares failure-to-completion costs in
seconds, and asks only the selected strategy to build a plan. A single feasible
strategy needs no cost profile; exact ties follow registration order. ERC uses
the plan's participants, restart/replacement operations, topology and state
source to coordinate recovery. Extensions can reuse these operations without
changing CAR. Strategy-specific measurement adapters are optional; new state
formats or execution operations require corresponding framework/communication
adapter support.

## Communication and regression checks

Run collective-only checks independently of Megatron:

```bash
bash exaft_midware_hcu/scripts/run_smoke.sh \
  --hostfile "$EXAFT_HOSTFILE" \
  --build-dir "$EXAFT_ROOT/exaft_midware_hcu/build" \
  --sync-dir "$EXAFT_RUN_ROOT/dp-smoke"

bash exaft_midware_hcu/scripts/run_hsdp_smoke.sh \
  --hostfile "$EXAFT_HOSTFILE" \
  --build-dir "$EXAFT_ROOT/exaft_midware_hcu/build" \
  --sync-dir "$EXAFT_RUN_ROOT/hsdp-smoke" \
  --bypass --failed-ranks 2,3 --replica-size 2
```

The acceptance markers are `EXAFT_MIDDLEWARE_HCU_SMOKE_PASS` and
`EXAFT_HSDP_SMOKE_SUITE_PASS`.

Repository regression tests are under `exaft_midware_hcu/tests/`:

```bash
source env.sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q exaft_midware_hcu/tests
```

## Reproducing paper experiments

Use matched model, topology, batch, optimizer, seed, allocation, and fault
placement settings for every compared recovery method. Record:

- the ExaFT and external Megatron commits;
- HCU, DTK, PyTorch, RCCL, and MPI versions;
- training and spare hostfiles, parallel topology, and model configuration;
- the failure rank or replica and injection point;
- complete per-rank logs and the first successful post-failure optimizer step;
- checkpoint size and full-state save/load time for framework checkpoint recovery;
- `Detect + Rebuild` and end-to-end `Recovery time` using the same recovery
  completion boundary for all systems.

The commands in **Recovery validation** provide the common checkpoint, bypass,
and migration entrypoints. Paper-scale experiments replace the small validation
model settings with the reported model configuration while retaining the same
launchers and acceptance evidence.

## HCU builds and compatibility

The RCCL build above enables HCU diagnostics. Omit `-DFTCCL_HCU=ON` on other platforms.
For the RCCL installer, standalone tools and plugins, run `export FTCCL_HCU=ON` before building.
The installer accepts `--gpu_targets` and the original option. HSL is a display label only.
Keep existing RCCL topology files and configuration values.

- Use `exaft_midware_hcu/` and `hcu_megatron`. On a fresh Linux checkout, the optional local links below support older launchers. Keep existing directories intact.
- Use `EXAFT_HCU_VISIBLE_DEVICES_ORDER`, `EXAFT_HCU_DISABLE_CUDA_FUSED_KERNELS` and `EXAFT_TEST_HCU`. The original ExaFT names for these three settings are accepted as fallbacks. The links below do not translate legacy FTCCL variables or library names. Smoke-test parsers must accept the HCU markers listed above.
- Match Slurm resource names to your cluster. Set `FT_GRES_TYPE` to the resource and model prefix for warm standby and dynamic checkpoint stage 7. For CM32, include the count in `FT_GRES`.

```bash
ln -sT exaft_midware_hcu exaft_midware_dcu
ln -sT hcu_megatron exaft_midware_hcu/python/dcu_megatron
```

## Upstream Attribution

This repository tracks a fixed upstream baseline.

- **Upstream project**: ExaFT
- **Upstream repository**: [https://github.com/hpdss-group/ExaFT.git](https://github.com/hpdss-group/ExaFT)
- **Upstream branch**: [`main`](https://github.com/hpdss-group/ExaFT/tree/main)
- **Upstream tag**: None (pinned by commit)
- **Upstream commit**: [`79162aa4a3ff45fefdb04353d914ba6e1e5b77c5`](https://github.com/hpdss-group/ExaFT/commit/79162aa4a3ff45fefdb04353d914ba6e1e5b77c5)
- **Upstream license**: [BSD-3-Clause](https://github.com/hpdss-group/ExaFT/blob/79162aa4a3ff45fefdb04353d914ba6e1e5b77c5/LICENSE)

**Modified by Hygon Information Technology Co., Ltd.** Hygon changes cover HCU
middleware entry points, training and recovery scripts, RCCL diagnostics and
build configuration. The original ExaFT copyright notices and license terms
are retained.

## License

ExaFT and Hygon's adaptations of ExaFT are licensed under [BSD-3-Clause](./LICENSE).
Third-party components retain their own license terms.

## Third-Party Notices

This repository includes modified [RCCL](./custom-rccl-dtk-26.04/LICENSE.txt)
and [NCCL](./exaft_lib/LICENSE.txt) sources. Megatron-LM, Megatron Bridge and
Cluster Manager are separate dependencies. See [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)
for component sources, licenses and copyright notices.
