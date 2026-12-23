# FTCCL

[English](README.md) | [简体中文](README.zh-CN.md)

Upstream repository: [hpdss-group/FTCCL](https://github.com/hpdss-group/FTCCL)

Upstream branch: `practice`

Upstream commit: [`8ab0d165358acd25efb57668b1302e0af48a4d13`](https://github.com/hpdss-group/FTCCL/commit/8ab0d165358acd25efb57668b1302e0af48a4d13)

Upstream license: [BSD-3-Clause](LICENSE)

Modified by Hygon Information Technology Co., Ltd. Changes cover HCU middleware entry points, experiments and RCCL diagnostics. See [component notices](THIRD_PARTY_NOTICES.md).

This branch includes [dynamic checkpointing](ftccl_midware_hcu/experiments/dynamic_checkpoint/), [warm standby](ftccl_midware_hcu/experiments/warm_standby/) and the [32-node Cluster Manager experiment](ftccl_midware_hcu/experiments/cm32/README.md). Use the experiment-specific Bridge and Core versions for CM32.

Large-scale distributed training runs for days on thousands of accelerators,
and a single rank failure can abort the whole job. FTCCL lets a training job
survive rank failures instead of losing the run: depending on the failure and
the cost trade-off, it restarts from the latest framework checkpoint, continues
with the failed replica removed, or restores the failed rank on a spare
device. Recovery stays transparent to the training framework above it.

FTCCL is the recovery counterpart of
[CCL-D](https://github.com/hpdss-group/CCL-D), which detects and localises
communication faults inside the communication library; together they cover
fault detection and recovery for distributed training. FTCCL is developed for
HCU/RCCL systems (a CUDA/NCCL implementation is included in this repository
as well) and integrates with Megatron-LM jobs running under Slurm or OpenMPI.

FTCCL is a fault-tolerant collective communication framework for distributed
training on HCU/RCCL systems. Its recovery workflow provides three paths:

- **Framework checkpoint** restarts the job from the latest complete Megatron
  checkpoint and restores the saved training state.
- **Bypass** removes the failed replica, rebuilds the surviving communication
  and training groups, and continues with a smaller world size.
- **Migration** restores the failed rank on a spare device while keeping the
  world size and surviving worker processes unchanged.

DP and HSDP share the same launch and recovery implementation. Framework
checkpoint, bypass, and migration use the common validation workflow below.

## Features

- **Three recovery paths** — framework checkpoint restart, bypass (continue
  with a smaller world size), and migration (restore the failed rank on a
  spare device), sharing one launch and validation workflow.
- **Transparent integration** — the original scheduler allocation, device
  binding, and Megatron command stay unchanged; FTCCL is enabled at the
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

## Repository structure

```text
FTCCL/
├── custom-rccl-dtk-26.04/      RCCL backend with FTCCL extensions
├── ftccl_midware_hcu/
│   ├── src/                      HIP/RCCL native interposer
│   ├── python/
│   │   ├── hcu_megatron/         HCU Megatron compatibility layer
│   │   └── ftccl_megatron_patch/  Recovery and CAR runtime
│   ├── scripts/                  Build, launch, recovery, and validation entries
│   ├── tests/                    Runtime, protocol, and launcher tests
│   └── experiments/              Recovery stress-matrix entry
├── datatest/                    Measurement and result-summary scripts
├── ftccl_lib/                   CUDA/NCCL implementation
├── ftccl_midware/               CUDA/NCCL middleware
├── env.sh                       HCU repository paths and FTCCL runtime defaults
├── README.md
└── README.zh-CN.md
```

The HCU implementation consists of `custom-rccl-dtk-26.04/` and
`ftccl_midware_hcu/`. Megatron-LM is an external dependency and is not vendored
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
before using FTCCL. Use the same absolute repository, library, and Python paths
on every worker node.

## Installation

### 1. Check out FTCCL and Megatron-LM

```bash
git clone https://github.com/HYGON-AI/FTCCL-das.git
cd FTCCL-das
export FTCCL_ROOT="$PWD"

# Use the HCU-compatible Megatron port for the target platform.
git clone --branch core_v0.15.0 --depth 1 \
  https://github.com/NVIDIA/Megatron-LM.git Megatron-LM
export MEGATRON_HOME="$FTCCL_ROOT/Megatron-LM"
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
  -S ftccl_midware_hcu \
  -B ftccl_midware_hcu/build \
  -DRCCL_ROOT="$FTCCL_ROOT/custom-rccl-dtk-26.04/build" \
  -DHIP_PATH="$HIP_PATH" \
  -DROCM_PATH="$ROCM_PATH"

cmake --build ftccl_midware_hcu/build -j "$(nproc)"
```

The required runtime libraries are:

```text
custom-rccl-dtk-26.04/build/librccl.so
ftccl_midware_hcu/build/libftccl_midware.so
```

### 4. Load the FTCCL environment

`env.sh` sets repository-local defaults for `FTCCL_ROOT`, `MEGATRON_HOME`,
`FTCCL_RCCL_HOME`, the two runtime libraries, and the required collective
settings. Every path can be overridden before sourcing it.

```bash
export MEGATRON_HOME=/absolute/path/to/megatron
source env.sh

test -r "$FTCCL_RCCL_HOME/librccl.so"
test -r "$FTCCL_MIDWARE_LIBRARY"
```

The Python compatibility packages under `ftccl_midware_hcu/python/` are loaded
through `PYTHONPATH`; they do not require a separate native build.

## Integrating FTCCL into an existing training job

Keep the original scheduler allocation, device binding, network configuration,
model arguments, and Megatron command. Add FTCCL at the worker boundary:

```bash
export FTCCL_ROOT=/absolute/path/to/FTCCL
export MEGATRON_HOME=/absolute/path/to/megatron
source "$FTCCL_ROOT/env.sh"
export FTCCL_ENABLE=1
source "$FTCCL_ROOT/ftccl_midware_hcu/scripts/megatron_env.sh"

exec python3 "$MEGATRON_HOME/pretrain_gpt.py" "$@"
```

Use the snippet in the worker script invoked by MPI or the scheduler. The
helper exports the modified RCCL library, preloads the FTCCL middleware, adds
the Python adapter, and enables the detector and recovery runtime. Set
`FTCCL_ENABLE=0` for the matching run without the Python recovery adapter.

Each job should use an independent shared control directory:

```bash
export FTCCL_BYPASS_DIR=/shared/path/to/this-job/ftccl-control
```

## Recovery validation

Checkpoint, bypass, and migration validation entries are kept together under
`ftccl_midware_hcu/scripts/`:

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
export FTCCL_TRANSFORMER_IMPL=local
export FTCCL_NORMALIZATION=RMSNorm
export FTCCL_NO_PERSIST_LAYER_NORM=1
export FTCCL_UNTIE_EMBEDDINGS_AND_OUTPUT_WEIGHTS=1
export FTCCL_GLOBAL_BATCH_SIZE=4
export FTCCL_RUN_ROOT=/shared/path/to/ftccl-run
```

For an explicit allocation, create hostfiles from the resources already
assigned to the job:

```bash
export FTCCL_HOSTFILE=/path/to/training.hosts
export FTCCL_MASTER_ADDR=<rank-0-host>
export FTCCL_MASTER_PORT=<free-port>
```

Each non-comment hostfile line uses the OpenMPI form `host slots=N`. With
Slurm, omit `FTCCL_HOSTFILE`; the launcher derives the training nodes from the
active allocation.

### Checkpoint and bypass

Run a matched control and fault case. `--inner` is the optimizer shard-group
size; `--inner 1` selects DP and larger values select HSDP for topology `1111`.

```bash
# Uninterrupted control
bash ftccl_midware_hcu/scripts/run_megatron_hsdp_e2e.sh \
  --mode no-kill --topology 1111 --inner 2 \
  --recovery-strategy bypass

# Bypass recovery
bash ftccl_midware_hcu/scripts/run_megatron_hsdp_e2e.sh \
  --mode real-kill --topology 1111 --inner 2 \
  --recovery-strategy bypass

# Framework checkpoint recovery
bash ftccl_midware_hcu/scripts/run_megatron_hsdp_e2e.sh \
  --mode real-kill --topology 1111 --inner 2 \
  --recovery-strategy checkpoint
```

The control marker is `FTCCL_HSDP_NO_KILL_PASS`; a successful recovery run
ends with `FTCCL_HSDP_REAL_KILL_PASS`. Preserve the per-rank logs and confirm a
successful post-recovery optimizer step.

For full-state checkpoint measurements, save and restore the model, optimizer,
and RNG state with fully parallel checkpoint save enabled. Keep the model,
parallelism, checkpoint path, and optimizer configuration identical between
the save and load runs.

### Migration

Migration requires a spare placement that is outside the training allocation.
For explicit hostfiles:

```bash
export FTCCL_SPARE_HOSTFILE=/path/to/spare.hosts
export FTCCL_MIGRATION_SPARE_DEVICE=0
export FTCCL_HSDP_INSTANCES=2
export FTCCL_MIGRATION_TRAIN_ITERS=12

bash ftccl_midware_hcu/scripts/run_megatron_migration_e2e.sh \
  --failure-rank 3 --snapshot-iteration 3
```

The E2E entry runs a matched control followed by the fault case. Success is
reported as:

```text
FTCCL_MIGRATION_E2E_PASS exact_state=1 exact_rank_local_losses=1
```

For a Slurm allocation, migration reserves the final allocated node as the
spare. With explicit placement, `FTCCL_HOSTFILE` and
`FTCCL_SPARE_HOSTFILE` describe the training and spare resources separately.

### Direct shared launcher

The same allocation can be reused for direct validation:

```bash
bash ftccl_midware_hcu/scripts/run_megatron_hsdp_multinode.sh \
  --recovery-strategy bypass --failure-events 1 --failure-replica random

bash ftccl_midware_hcu/scripts/run_megatron_hsdp_multinode.sh \
  --recovery-strategy migrate --failure-rank 3
```

The principal launcher variables are:

| Variable | Purpose |
| --- | --- |
| `FTCCL_HOSTFILE` | Explicit training hostfile |
| `FTCCL_SPARE_HOSTFILE` | Explicit migration spare hostfile |
| `FTCCL_RUN_ROOT` | Shared logs, synchronization files, and results |
| `FTCCL_MASTER_ADDR`, `FTCCL_MASTER_PORT` | Rank-0 rendezvous endpoint |
| `FTCCL_HSDP_INSTANCES` | Number of optimizer replica groups |
| `FTCCL_MIGRATION_SPARE_DEVICE` | Device used by the replacement rank |

The Python demo entries expose the complete model, failure, and placement
options through `--help`.

## Cost-aware adaptive recovery

CAR is an optional middleware policy that selects checkpoint restart, bypass,
or migration using measurements from the target workload:

```bash
bash ftccl_midware_hcu/scripts/run_megatron_hsdp_multinode.sh \
  --recovery-strategy migrate \
  --car-profile /path/to/measured-car-profile.json
```

The run directory records the selected strategy in `car.decision.json` and the
updated measurements in `car.profile.json`.

### Extensible recovery strategies

Strategies live in `ftccl_midware_hcu/python/ftccl_megatron_patch/recovery_strategies/`,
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
bash ftccl_midware_hcu/scripts/run_smoke.sh \
  --hostfile "$FTCCL_HOSTFILE" \
  --build-dir "$FTCCL_ROOT/ftccl_midware_hcu/build" \
  --sync-dir "$FTCCL_RUN_ROOT/dp-smoke"

bash ftccl_midware_hcu/scripts/run_hsdp_smoke.sh \
  --hostfile "$FTCCL_HOSTFILE" \
  --build-dir "$FTCCL_ROOT/ftccl_midware_hcu/build" \
  --sync-dir "$FTCCL_RUN_ROOT/hsdp-smoke" \
  --bypass --failed-ranks 2,3 --replica-size 2
```

The acceptance markers are `FTCCL_MIDDLEWARE_HCU_SMOKE_PASS` and
`FTCCL_HSDP_SMOKE_SUITE_PASS`.

Repository regression tests are under `ftccl_midware_hcu/tests/`:

```bash
source env.sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q ftccl_midware_hcu/tests
```

## Reproducing paper experiments

Use matched model, topology, batch, optimizer, seed, allocation, and fault
placement settings for every compared recovery method. Record:

- the FTCCL and external Megatron commits;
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

- Use `ftccl_midware_hcu/` and `hcu_megatron`. On a fresh Linux checkout, the optional local links below support older launchers. Keep existing directories intact.
- Use `FTCCL_HCU_VISIBLE_DEVICES_ORDER`, `FTCCL_HCU_DISABLE_CUDA_FUSED_KERNELS` and `FTCCL_TEST_HCU`. The previous variable names remain fallbacks. Smoke-test parsers must accept the HCU markers listed above.
- Match Slurm resource names to your cluster. Set `FT_GRES_TYPE` to the resource and model prefix for warm standby and dynamic checkpoint stage 7. For CM32, include the count in `FT_GRES`.

```bash
ln -sT ftccl_midware_hcu ftccl_midware_dcu
ln -sT hcu_megatron ftccl_midware_hcu/python/dcu_megatron
```

## License

FTCCL is released under the [BSD 3-Clause License](LICENSE).

The retained RCCL/NCCL source components keep their upstream license files,
including `custom-rccl-dtk-26.04/LICENSE.txt` and `ftccl_lib/LICENSE.txt`.
The external Megatron checkout is governed by its upstream license.
