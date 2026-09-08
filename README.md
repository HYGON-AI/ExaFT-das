# FTCCL

[English](README.md) | [简体中文](README.zh-CN.md)

FTCCL is a fault-tolerant collective communication framework for distributed
training. This repository contains the DCU/RCCL implementation and its
integration with Megatron-LM.

The DCU workflow provides two recovery paths. **Bypass** removes an affected
replica and resumes training with the surviving workers. **Migration** restores
a failed rank on a spare device while keeping the world size and surviving
worker processes unchanged. DP and HSDP use the same training launchers.

## Repository structure

```text
custom-rccl-dtk-26.04/  RCCL implementation with FTCCL extensions
ftccl_midware_dcu/      DCU middleware, recovery runtime, launchers, and tests
Megatron-LM/            Megatron-LM used by the artifact
jobs/                   Cluster-specific experiment wrappers
datatest/               Communication and recovery benchmarks
env.sh                  Runtime environment configuration
```

The `ftccl_lib/` and `ftccl_midware/` directories contain the CUDA/NCCL version
and are not used by the DCU workflow described below.

## Installation and integration

Follow this section in order: prepare the environment, install Python
dependencies, build the libraries, make the Python adapter discoverable,
then enable FTCCL in the existing training workers. Installation does not
require running a training demo.

### 1. Prepare the platform and checkout

Use Linux with the DCU driver, DTK/HIP toolchain and matching DCU-enabled
PyTorch supplied for your hardware. Install/activate that environment before
the commands below; a generic CUDA or CPU PyTorch wheel is not a substitute.

| Component | Requirement / reference version |
| --- | --- |
| DTK/HIP | The bundled RCCL fork targets DTK 26.04. Driver, compiler and PyTorch HIP binaries must match the platform. |
| PyTorch | Reference package: `2.9.0+das.opt1.dtk2604`, a DCU build, not the generic PyPI `torch==2.9.0` wheel. |
| Python | Repository minimum: 3.10; reference environment: 3.11.9. Python development headers are needed for C++ extensions. |
| MPI | OpenMPI with development headers and `mpicxx`; reference environment: OpenMPI 5.0.3. Use the same MPI installation for build and launch. |
| Build tools | CMake >= 3.18, Make, Git, a C++17 compiler and `hipcc`. RCCL also needs `rocm-cmake`; supply it through the platform/CMake prefix or allow the build's dependency download. |
| Megatron | Use this checkout's `Megatron-LM/`, whose Core version is 0.15.0. Do not replace it with an unrelated PyPI or upstream checkout. |

Reference versions identify an available software stack, not a guarantee for
every device, driver or parallel topology. Obtain DCU binary packages from
your platform provider; no public wheel URL is assumed here.

Clone the repository, select the DCU branch and retain its absolute paths:

```bash
git clone https://gitee.com/niheartent/ftccl.git
cd ftccl
git switch lxc-dcu
export FTCCL_ROOT="$PWD"
export MEGATRON_HOME="$FTCCL_ROOT/Megatron-LM"
export MEGATRON_SKIP_UNIFIED_MEMORY_BUILD=1
```

The checked-in `env.sh` is a site-configuration example, not a portable
environment installer. For the supplied demo/E2E scripts, adapt its module,
library and network settings to your site before sourcing it; those scripts
source it again. For attachment to an existing job, keep your working platform
environment instead. Do not preload the FTCCL libraries during installation.

Set `ROCM_PATH` to your DTK/ROCm prefix and `HIP_PATH` to its HIP installation
prefix. Put their compilers/libraries and your MPI installation on the
environment search paths. Set `GPU_TARGETS` to the target architecture reported
by your platform tools (for example, a `gfx...` identifier; separate multiple
targets with semicolons). Do not assume the fork's default `gfx936` matches
your devices.

```bash
: "${ROCM_PATH:?Set the DTK/ROCm installation prefix}"
: "${HIP_PATH:?Set the HIP installation prefix}"
: "${GPU_TARGETS:?Set the target gfx architecture(s)}"
command -v python3 hipcc mpicxx cmake
python3 --version
hipcc --version
mpirun --version
```

Across nodes, use the same absolute repository/library/Python paths and
shared writable synchronization/run directories. Configure worker SSH access,
rank-0 rendezvous address, hostname resolution and free ports before launching.
An explicit hostfile describes an existing allocation; the shared launcher
can also use an active Slurm allocation. See the separate Slurm checkpoint
wrapper below if submission is needed.

### 2. Install Python dependencies

In the activated DCU Python environment, install the base training/build
dependencies and this checkout's Megatron Core. `--no-deps` prevents the
Megatron installation from replacing the platform's PyTorch. The Python 3
used by `pip`, `pybind11` and the compiler must be the same environment.

```bash
python3 -m pip install \
  'numpy<2.0.0' 'packaging>=24.2' 'setuptools>=80.0.0' \
  pybind11 einops tqdm pyyaml psutil
python3 -m pip install --no-deps --no-build-isolation -e "$MEGATRON_HOME"
```

The editable install builds Megatron's C++ dataset helper when the development
toolchain is available; it is separate from the DCU adapter. Megatron can also
compile dataset helpers during training startup. Do not install the upstream
`[dev]` dependency bundle wholesale into a DCU environment: it includes
CUDA/NVIDIA-specific components.

Install optional dependencies for the workflow you select:

```bash
python3 -m pip install transformers sentencepiece tiktoken
python3 -m pip install 'tensorstore!=0.1.46,!=0.1.72'
python3 -m pip install pytest
```

The first line is for real-data/tokenizer workflows, the second for checkpoint
backends that require TensorStore, and the third for repository tests. The
small `local`-transformer examples use mock data and do not require Transformer
Engine. The Llama 70B/405B scripts request Transformer Engine and FlashAttention;
install DCU-compatible builds matching your PyTorch/DTK before using those
paths. Likewise, compiled PyTorch/Triton paths require the platform-compatible
Triton stack; installing an arbitrary CUDA wheel is not a portability fix.

### 3. Build the RCCL backend and middleware

From the repository root, build RCCL for the selected device architecture:

```bash
CXX="$(command -v hipcc)" CC="$(command -v hipcc)" cmake \
  -S custom-rccl-dtk-26.04 \
  -B custom-rccl-dtk-26.04/build_lxc \
  -DROCM_PATH="$ROCM_PATH" \
  -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
  -DGPU_TARGETS="$GPU_TARGETS"

cmake --build custom-rccl-dtk-26.04/build_lxc -j "$(nproc)"
```

Check the configure output's selected GPU targets before compiling. Build the
middleware and smoke-test binaries against that exact backend:

```bash
CXX=hipcc cmake \
  -S ftccl_midware_dcu \
  -B ftccl_midware_dcu/build_lxc_hip \
  -DRCCL_ROOT="$FTCCL_ROOT/custom-rccl-dtk-26.04/build_lxc" \
  -DHIP_PATH="$HIP_PATH" \
  -DROCM_PATH="$ROCM_PATH"

cmake --build ftccl_midware_dcu/build_lxc_hip -j "$(nproc)"
```

Expected outputs are `custom-rccl-dtk-26.04/build_lxc/librccl.so` and
`ftccl_midware_dcu/build_lxc_hip/libftccl_midware.so`. Bypass requires both,
including for a no-failure control. Migration uses native RCCL communicator
abort/recreation and does not preload the bypass interposer.

### 4. Make the Python adapter discoverable

`ftccl_midware_dcu/python/dcu_megatron/` is the bundled Python compatibility
layer for legacy DCU Megatron imports. It has no separate native build or
`pip install dcu_megatron` step. It disables the legacy CUDA fused-kernel build
by default; this does not build Transformer Engine, FlashAttention or other
optional extensions. `MEGATRON_SKIP_UNIFIED_MEMORY_BUILD=1` separately skips
Megatron's CUDA unified-memory extension build on the DCU path.

Both `ftccl_midware_dcu/python` and `Megatron-LM` must be on `PYTHONPATH` before
the training Python process starts. The helper in the next step does this.
Python then discovers `sitecustomize.py`, which installs
`ftccl_megatron_patch` when enabled; training entrypoints can resolve
`dcu_megatron.megatron_adaptor` from the bundled compatibility package.

Before enabling recovery, this check locates both packages and reports the
PyTorch HIP build without starting training or a distributed process group:

```bash
FTCCL_ENABLE=0 \
PYTHONPATH="$FTCCL_ROOT/ftccl_midware_dcu/python:$MEGATRON_HOME${PYTHONPATH:+:${PYTHONPATH}}" \
python3 - <<'PY'
import importlib.util
import torch

assert torch.version.hip, "A DCU/HIP PyTorch build is required"
print("PyTorch:", torch.__version__, "HIP:", torch.version.hip)
for name in ("dcu_megatron", "ftccl_megatron_patch"):
    spec = importlib.util.find_spec(name)
    assert spec is not None, f"Missing package: {name}"
    print(name, spec.origin)
PY
```

Package discovery is not a training or recovery acceptance test. The printed
adapter paths should point into this checkout, not an unrelated installation.

### 5. Integrating an existing training job (`FTCCL_ENABLE=1`)

FTCCL attaches to the original training command. It does not choose the DCU
model, allocate devices, or replace the model configuration. Keep the working
DTK/PyTorch/Megatron environment, scheduler allocation, network configuration,
and training arguments. The backend must be built for that environment; this
DCU entry does not automatically select or validate a CUDA/NCCL installation.

Set the installation and library paths once in the job environment:

```bash
: "${FTCCL_ROOT:?Set the repository root from step 1}"
export MEGATRON_HOME="$FTCCL_ROOT/Megatron-LM"
export FTCCL_BACKEND_LIBRARY="$FTCCL_ROOT/custom-rccl-dtk-26.04/build_lxc/librccl.so"
export FTCCL_MIDWARE_LIBRARY="$FTCCL_ROOT/ftccl_midware_dcu/build_lxc_hip/libftccl_midware.so"
test -r "$FTCCL_BACKEND_LIBRARY"
test -r "$FTCCL_MIDWARE_LIBRARY"
export FTCCL_ENABLE=1
```

The paths above match the repository build layout; override them for your
installation. In the existing **worker launch script**, before Python starts:

```bash
source "$FTCCL_ROOT/ftccl_midware_dcu/scripts/megatron_env.sh"
exec python3 "$MEGATRON_HOME/pretrain_gpt.py" "$@"
```

Alternatively, the same worker-level attachment can be written explicitly:

```bash
export LD_LIBRARY_PATH="${FTCCL_BACKEND_LIBRARY%/*}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export LD_PRELOAD="$FTCCL_MIDWARE_LIBRARY${LD_PRELOAD:+:${LD_PRELOAD}}"
export PYTHONPATH="$FTCCL_ROOT/ftccl_midware_dcu/python:$MEGATRON_HOME${PYTHONPATH:+:${PYTHONPATH}}"
export FTCCL_DETECT_ENABLE=1
exec python3 "$MEGATRON_HOME/pretrain_gpt.py" "$@"
```

Save the first worker snippet above as a shared `/path/to/ftccl-worker.sh`.
Retain the original MPI options and training arguments, and launch that script
(angle-bracket fields below are placeholders):

```text
mpirun <original MPI options> bash /path/to/ftccl-worker.sh <original training arguments>
```

Ensure the launcher exports the job variables to remote workers. Install
`LD_PRELOAD` in the worker, not in the MPI supervisor. Existing `RANK`,
`LOCAL_RANK`, and `WORLD_SIZE` take precedence; the public Python entry fills
missing values from OpenMPI. Rendezvous address/ports remain the original
launcher's responsibility. Keep MPI's nonzero-exit policy compatible with
survivor recovery; the supplied demo already configures this.

`FTCCL_BACKEND_LIBRARY` takes precedence over the compatible old name
`FTCCL_FCCL_LIBRARY`. `FTCCL_ENABLE=0` skips Python adapter installation and
disables the bypass/detector paths before Python training starts; it does not
unload a preloaded library or control unrelated native executables. Without
the public switch, legacy Python callers retain their previous behavior.

The public entry selects the existing shared DP/HSDP recovery runtime, which
reads parallelism from Megatron. It currently requires a supported
Megatron-FSDP/distributed-optimizer configuration; it does not make arbitrary
training configurations fault tolerant. An explicit `FTCCL_RECOVERY_MODE=dp`
retains the older DP adapter. Keep the modified backend's required collective
settings (`NCCL_ALGO=Ring`, `NCCL_PROTO=SIMPLE`, and `NCCL_CCLD_ENABLE=1`) in
the platform/job configuration. Model, batch, device visibility and network
interface settings are not rewritten by the attachment helper.
Follow Megatron's environment requirements for the selected topology; for
example, its FSDP path rejects `CUDA_DEVICE_MAX_CONNECTIONS=1`.

Each job must use an independent `FTCCL_BYPASS_DIR`; for multi-node runs it
must be a shared path. Its default `/tmp/ftccl_bypass` is for a single local
job only. No fixed world size, victim rank or post-recovery batch is injected.
Migration still uses its supervisor and spare-placement plan described below;
preloading alone does not launch replacement ranks.

## Script entry points

All entries below are under `ftccl_midware_dcu/scripts/`. Demo scripts run a
small training experiment; E2E scripts exercise the shared launch path. The
launchers orchestrate workers and checks; recovery itself is implemented in
the middleware and Python runtime.

| Script | Role and usage |
| --- | --- |
| `run_megatron_hsdp_real_kill_demo.py` | Bypass demo: launch Megatron workers, resolve a failed replica, issue real `SIGKILL`, and check survivor recovery and completion. Use `--no-kill` for a control. |
| `run_megatron_hsdp_e2e.sh` | Bypass E2E entry: select `--mode no-kill`, `real-kill`, or `real-kill-3fail`; use `--topology 1111 --inner N`. Delegates to the shared launcher. |
| `run_megatron_hsdp_multinode.sh` | Shared allocation/environment launcher for both paths. Uses Slurm or `FTCCL_HOSTFILE`; `--recovery-strategy migrate` selects migration and reserves a spare. Additional arguments reach the selected demo. |
| `run_megatron_migration_demo.py` | Generate placements, start the supervisor, and inject one non-rank-0 failure after a committed snapshot. Use `--spare-device` locally or `--spare-hostfile` across nodes. `--car-profile PATH` enables adaptive recovery instead of fixed migration. |
| `run_megatron_migration_e2e.sh` | Run a no-failure control followed by migration with the same configuration; compare every rank's final full state and per-iteration local losses. |
| `run_megatron_migration.py` | Migration supervisor/worker entry, normally called by the demo. Accepts `--fault-mode --plan PATH --run-dir PATH --master-addr HOST`, followed by `--` and the training script/arguments. Coordinates snapshots, confirms worker exit, starts the replacement, and checks recovery. It does not inject the demo failure itself. |
| `run_smoke.sh` | DP all-reduce smoke test. Requires `--hostfile`; `--bypass --dead-rank R` exercises removal of one rank without running Megatron. |
| `run_hsdp_smoke.sh` | Multi-rank collective smoke test. Use `--bypass --failed-ranks 2,3 --replica-size 2`; supports sequential failure groups. |
| `ftccl_bypassctl.py` | Publish, inspect, or clear bypass control files with `request`, `status`, and `clear`. It neither launches training nor sends `SIGKILL`. |
| `megatron_env.sh` | Load FTCCL into an existing training worker: select the backend/interposer and Python adapter without changing devices, network interfaces, or model arguments. |

## Cost-aware adaptive recovery (CAR)

CAR is a middleware policy, not a fourth recovery mechanism. It first filters
feasible **checkpoint, bypass and migration** candidates, then minimizes their
estimated remaining completion time using the paper's three cost equations.
The supervisor publishes one decision after confirming worker failure; every
worker executes that same generation's decision.

Enable it through the existing allocation/environment launcher:

```bash
# Use the already allocated Slurm nodes or FTCCL_HOSTFILE/FTCCL_SPARE_HOSTFILE.
bash ftccl_midware_dcu/scripts/run_megatron_hsdp_multinode.sh \
  --recovery-strategy migrate \
  --car-profile /path/to/measured-car-profile.json
```

Here `migrate` selects the existing **spare-aware allocation path**, not CAR's
final recovery choice. The demo also accepts `--car-profile` directly. For an
existing placement plan, without demo fault injection (define `MEGATRON_ARGS`
as the argument array from the existing training command):

```bash
python3 ftccl_midware_dcu/scripts/run_megatron_migration.py \
  --fault-mode --car-profile /path/to/measured-car-profile.json \
  --plan /path/to/placements.json --run-dir /shared/job/car-run \
  --master-addr coordinator-host --master-port 30620 \
  -- "${MEGATRON_ARGS[@]}"
```

Use a new private run directory shared by all training and spare hosts. The
supervisor inherits the existing platform environment; only training children
enable the CAR adapter. Existing launch commands without `--car-profile` keep
their fixed strategy. Setting `FTCCL_HSDP_RECOVERY_STRATEGY=car` alone is not a
replacement for the supervisor and its placement/profile inputs.

| Selected strategy | Executed recovery |
| --- | --- |
| Checkpoint | Stop the remaining original workers, restart all ranks on the recovery allocation, and restore the designated checkpoint. Replayed samples contribute to the cost. |
| Bypass | Retire the complete affected replica closure, retain active survivor processes, rebuild their groups and restore their latest committed state. |
| Migration | Retain survivor processes, launch only failed ranks on verified compatible spares, and restore the latest committed state at the original world size. |

### Measurements and decision records

The profile schema is `ftccl.car.profile.v1`. `configurations` maps
`car_profile.configuration_id(topology)` to an object containing the exact
`topology`, measured `throughput` in **samples/second**, and measured phase
fields for each candidate:

| Profile section | Fields; times are seconds and bandwidth is bytes/second |
| --- | --- |
| `checkpoint` | `restart_seconds`, `bandwidth_bytes_per_second`, `init_seconds` |
| `bypass` | `reconfigure_seconds`, `adapt_seconds` |
| `migration` | `allocate_seconds`, `bandwidth_bytes_per_second`, `join_seconds`, `adapt_seconds` |

Use the exact topology/workload object emitted in `ready.<rank>.json` or
`car.profile.json`; bypass needs the resulting reduced world size and optimizer
instance count. `CostModel.observe_training(topology, samples, seconds)` and
`CostModel.observe_recovery(strategy, topology, phases)` build/update these
records, and `CostModel.to_dict()` produces the serializable profile. Use
measurements from the same execution path and workload, not arbitrary example
constants. State-transfer bytes and remaining/replayed samples are read from
the actual committed state at the fault, not copied from an old profile.

An empty profile is valid for a no-fault measurement run (`--no-kill` on the
demo): `{"schema":"ftccl.car.profile.v1","configurations":{}}`. That records
the current layout's throughput, **not** unknown recovery latencies or the
throughput of unexecuted layouts. Bootstrap those fields from profiling before
an adaptive fault run. With multiple feasible candidates, missing measurements
cause an explicit error; CAR never invents a cost or treats missing profiling
as physical infeasibility. A single feasible candidate needs no cost comparison.

`car.decision.json` records the generation, physical failures, active ranks,
restoration point, feasibility context and costs. `car.profile.json` stores
updated measured throughput/recovery phases; it does not overwrite the input
profile. `restored.*.json`, `progress.*.json` and `result.json` verify restoration,
process identity and continued progress. Training throughput measurements
exclude CAR's state-publication wait; the first recovered iteration is excluded
from the steady-state update.

### Current adapter scope

The CAR adapter supports one planned non-coordinator failure event under the
existing DP/HSDP migration restrictions (TP/PP/CP/EP=1 and deterministic data
loading). It preserves global batch size and the sample target; bypass is
infeasible if the surviving ranks cannot form an integral microbatch count.
Model/optimizer shards must remain recoverable as complete replicas. Spares
must pass device/software compatibility and job-rendezvous checks.

The current adapter uses native RCCL abort/reinitialization for its recovery
groups. It synchronously writes full-state runtime snapshots into
`iteration.<N>/` at each committed iteration starting at the designated
checkpoint iteration. That first snapshot remains the checkpoint rollback
point; later snapshots provide the latest committed in-place recovery state.
This disk-backed implementation adds I/O and storage overhead and is **not** a
claim of memory-only recovery or the paper's performance. Provision storage
for the run; snapshots are retained. The fixed-rank `--verify-state` observer
and migration comparison E2E are not applicable when CAR may shrink the world.

CAR has unit/protocol and installed-wrapper tests without training; real-DCU
training recovery and performance must be validated separately before claiming
paper-scale results. Existing bypass/migration validation does not establish
CAR validation automatically.

## Running the training examples

The following are optional functional tests, not prerequisites for attaching
FTCCL to an existing job. Run them from the repository root. They use a small mock-data GPT
configuration: two layers, hidden size 128, sequence length 64, BF16, and
TP/PP/CP/EP=1. The `local` transformer implementation avoids requiring
Transformer Engine for these examples; it is not a general replacement for
all Megatron configurations.

```bash
source env.sh
export MEGATRON_SKIP_UNIFIED_MEMORY_BUILD=1
export FTCCL_TRANSFORMER_IMPL=local
export FTCCL_NORMALIZATION=RMSNorm
export FTCCL_NO_PERSIST_LAYER_NORM=1
export FTCCL_UNTIE_EMBEDDINGS_AND_OUTPUT_WEIGHTS=1
export FTCCL_GLOBAL_BATCH_SIZE=4
export FTCCL_RUN_ROOT="$PWD/runs/example-$(date +%Y%m%d_%H%M%S)-$$"
mkdir -p "$FTCCL_RUN_ROOT"
```

These local examples assume training devices 0–3; migration additionally needs an unused
device 4 in the single-node examples. Adjust device placement and batch size
when changing the allocation. If running OpenMPI as root inside a container,
also set `OMPI_ALLOW_RUN_AS_ROOT=1` and `OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1`.
The hostfile launcher no longer imposes a device ordering. It preserves the
worker's existing visibility unless `FTCCL_DCU_VISIBLE_DEVICES_ORDER` is
explicitly set. Do not override a scheduler's device mask merely to copy a demo.

Use a fresh run root for each experiment and free, non-overlapping port ranges
for concurrent runs. The bypass demo recreates its `--sync-dir` and `--log-dir`,
and smoke scripts recreate `--sync-dir`; never pass a repository root, shared
data directory, or another run's directory. Migration rejects an existing
`--run-dir` or adjacent plan file.

### Bypass demo

This four-rank example uses two replicas with two optimizer shards each. The
supervisor waits for recovery to be armed, kills replica 1 (ranks 2 and 3), and
lets ranks 0 and 1 continue in their original processes. No spare is needed.

```bash
python3 ftccl_midware_dcu/scripts/run_megatron_hsdp_real_kill_demo.py \
  --world-size 4 --num-distributed-optimizer-instances 2 \
  --global-batch-size 4 --train-iters 12 \
  --transformer-impl local --normalization RMSNorm \
  --no-persist-layer-norm --untie-embeddings-and-output-weights \
  --failure-events 1 --failure-replica 1 --failure-delays 0 \
  --recovery-strategy bypass --master-port 30620 \
  --sync-dir "$FTCCL_RUN_ROOT/bypass-demo/sync" \
  --log-dir "$FTCCL_RUN_ROOT/bypass-demo/logs"
```

For a control, add `--no-kill` and use separate directories. A successful fault
run ends with `FTCCL_HSDP_REAL_KILL_PASS`; a control ends with
`FTCCL_HSDP_NO_KILL_PASS`. Preserve the per-rank logs and control files. Check
that post-recovery training performs optimizer updates, not only that the
processes exit successfully. This configuration shrinks world/global batch
from 4 to 2.

### Bypass E2E

Create an explicit hostfile for the four already-allocated local devices:

```bash
printf '%s slots=4\n' "$(hostname)" > "$FTCCL_RUN_ROOT/training.hosts"
export FTCCL_HOSTFILE="$FTCCL_RUN_ROOT/training.hosts"
export FTCCL_MASTER_ADDR="$(hostname)"
export FTCCL_MASTER_PORT=30630
export FTCCL_NO_KILL_ITERS=12
export FTCCL_REAL_KILL_ITERS=12

bash ftccl_midware_dcu/scripts/run_megatron_hsdp_e2e.sh \
  --mode no-kill --topology 1111 --inner 2 --recovery-strategy bypass

bash ftccl_midware_dcu/scripts/run_megatron_hsdp_e2e.sh \
  --mode real-kill --topology 1111 --inner 2 --recovery-strategy bypass
```

`1111` means TP=PP=CP=EP=1 and is the only topology accepted by this E2E
wrapper. `--inner` is the shard-group size; optimizer instances equal
`world_size / inner`. With topology `1111`, `--inner 1` selects unsharded DP,
and larger values select HSDP. A bypass run must leave at least one valid
replica and keep rank 0 alive.

The default real-kill length is 200 iterations; the example overrides it to
12. `--mode real-kill-3fail` requests three sequential replica failures and
defaults to 24 iterations; it requires enough removable replicas and cannot
be used with this two-replica allocation. Use `bypass` for the documented
workflow; the presence of other strategy names in argument parsing is not a
claim that they are implemented or validated.

### Migration demo

Migration keeps all four rank identities and the world size. This example
commits the iteration-3 snapshot, injects a real rank-3 failure after training
advances beyond it, and restores rank 3 on local device 4. Surviving workers
are not restarted.

```bash
python3 ftccl_midware_dcu/scripts/run_megatron_migration_demo.py \
  --world-size 4 --num-distributed-optimizer-instances 2 \
  --global-batch-size 4 --train-iters 12 \
  --failure-rank 3 --snapshot-iteration 3 --spare-device 4 \
  --master-port 30640 --verify-state \
  --run-dir "$FTCCL_RUN_ROOT/migration-demo"
```

The demo defaults to the local/RMSNorm model settings used above. Add
`--no-kill` with a fresh run directory for an uninterrupted control. The
success marker is `FTCCL_MIGRATION_DEMO_PASS`; `result.json` records the
supervisor outcome. `--verify-state` additionally records final per-rank
state and local losses. It does not compare against a control unless
`--compare-with CONTROL_RUN` is supplied on the fault run.

The demo creates the plan and invokes `run_megatron_migration.py` in
`--fault-mode`. That supervisor commits snapshots, confirms the planned
worker's exit, interrupts old communicators, starts the replacement, and
coordinates restoration. Calling the core without `--fault-mode` uses the
separate planned-boundary migration path, not this fault-recovery experiment.

### Migration E2E

Reuse the four-slot training hostfile. A separate spare hostfile can name the
same host only if the selected device does not overlap training devices:

```bash
printf '%s slots=1\n' "$(hostname)" > "$FTCCL_RUN_ROOT/spare.hosts"
export FTCCL_SPARE_HOSTFILE="$FTCCL_RUN_ROOT/spare.hosts"
export FTCCL_MIGRATION_SPARE_DEVICE=4
export FTCCL_HSDP_INSTANCES=2
export FTCCL_MIGRATION_TRAIN_ITERS=12
export FTCCL_MASTER_PORT=30650

bash ftccl_midware_dcu/scripts/run_megatron_migration_e2e.sh \
  --failure-rank 3 --snapshot-iteration 3
```

The script runs a control and a fault run through the same shared launcher.
It enables `--verify-state` for both and passes the control directory to
`--compare-with` for the fault run. Acceptance requires
`FTCCL_MIGRATION_E2E_PASS exact_state=1 exact_rank_local_losses=1` and a passing
`comparison.json`, not just a successful replacement launch. Outputs are
under a unique `migration-e2e-*` directory inside `FTCCL_RUN_ROOT`, with
`control` and `fault` subdirectories.

### Shared allocation and multi-node launcher

`run_megatron_hsdp_multinode.sh` is shared by both E2E paths. It loads `env.sh`,
prepares hostfiles, computes the world size, and invokes the selected demo.
It can also be called directly after configuring the environment:

```bash
bash ftccl_midware_dcu/scripts/run_megatron_hsdp_multinode.sh \
  --recovery-strategy bypass --failure-events 1 --failure-replica random

bash ftccl_midware_dcu/scripts/run_megatron_hsdp_multinode.sh \
  --recovery-strategy migrate --failure-rank 3
```

For a Slurm allocation, omit `FTCCL_HOSTFILE` and `FTCCL_SPARE_HOSTFILE`.
Bypass uses all allocated nodes. Migration reserves the last allocated node
as the spare, so at least two nodes are required. For explicit hostfiles,
migration requires a separate `FTCCL_SPARE_HOSTFILE`; its first host supplies
the replacement device. Hostfiles describe allocated resources; they do not
allocate them. Each active line must contain `host slots=N`.

| Variable | Meaning |
| --- | --- |
| `FTCCL_HOSTFILE`, `FTCCL_SPARE_HOSTFILE` | Explicit training/spare hostfiles; override Slurm-derived placement. |
| `FTCCL_SLOTS_PER_NODE` | Training slots per Slurm node; default 8. |
| `FTCCL_HSDP_INSTANCES` | Number of optimizer replica groups; shared-launcher default is world/2. |
| `FTCCL_MASTER_ADDR`, `FTCCL_MASTER_PORT` | Rank-0 rendezvous; defaults to first training host and port 30630. |
| `FTCCL_RUN_ROOT` | Hostfiles, logs, synchronization files, and migration outputs; default `runs/jobs/${SLURM_JOB_ID:-manual}`. |
| `FTCCL_NO_KILL_ITERS`, `FTCCL_REAL_KILL_ITERS` | Direct shared-launcher lengths; defaults 4 and 8. E2E wrappers set their own lengths as described above. |
| `FTCCL_GLOBAL_BATCH_SIZE`, `FTCCL_TP`, `FTCCL_PP`, `FTCCL_CP`, `FTCCL_EP` | Batch/topology configuration; the migration demo and bypass E2E require TP/PP/CP/EP=1. |
| `FTCCL_MIGRATION_SPARE_DEVICE` | Device on the spare host; default 0. Must not overlap training placement. |
| `FTCCL_MIGRATION_SNAPSHOT_ITERATION` | Committed snapshot iteration; default 3. |
| `FTCCL_TIMEOUT_SECONDS` | Demo timeout; default 900 seconds through the shared launcher. |

Model options such as `FTCCL_NUM_LAYERS`, `FTCCL_HIDDEN_SIZE`,
`FTCCL_SEQ_LENGTH`, and `FTCCL_TRANSFORMER_IMPL` are passed through by the
shared launcher. The direct Python demos accept corresponding CLI options;
use their `--help` for the complete list.

## Communication tests and control tools

Communication smoke tests validate collectives independently of Megatron.
Their bypass mode publishes requests and uses cooperative victim exit/no-op
behavior; it is not the real-`SIGKILL` training demo. Smoke hostfiles must use
the same slot count on every node.

```bash
bash ftccl_midware_dcu/scripts/run_smoke.sh \
  --hostfile "$FTCCL_HOSTFILE" \
  --build-dir "$PWD/ftccl_midware_dcu/build_lxc_hip" \
  --sync-dir "$FTCCL_RUN_ROOT/dp-smoke"

bash ftccl_midware_dcu/scripts/run_smoke.sh \
  --hostfile "$FTCCL_HOSTFILE" \
  --build-dir "$PWD/ftccl_midware_dcu/build_lxc_hip" \
  --sync-dir "$FTCCL_RUN_ROOT/dp-bypass" --bypass --dead-rank 3

bash ftccl_midware_dcu/scripts/run_hsdp_smoke.sh \
  --hostfile "$FTCCL_HOSTFILE" \
  --build-dir "$PWD/ftccl_midware_dcu/build_lxc_hip" \
  --sync-dir "$FTCCL_RUN_ROOT/hsdp-smoke" \
  --bypass --failed-ranks 2,3 --replica-size 2
```

Acceptance markers are `FTCCL_MIDDLEWARE_DCU_SMOKE_PASS` and
`FTCCL_HSDP_SMOKE_SUITE_PASS`, respectively. For sequential HSDP collective
tests on at least six ranks, use `--failed-ranks '2,3;4,5' --failure-events 2
--replica-size 2`. These ranks must exist, exclude rank 0, and leave survivors.

Inspect the control directory of an existing bypass run with:

```bash
python3 ftccl_midware_dcu/scripts/ftccl_bypassctl.py \
  --sync-dir "$FTCCL_RUN_ROOT/bypass-demo/sync" status
```

For manual integrations, `request --replica 1 --world-size 4` submits a logical
replica request for the middleware to resolve; `request --rank 3 --world-size 4`
submits a physical request. These commands write control state and must not be
sent into an automatically supervised run. `--mark-killed` writes a marker,
not an OS signal. Use `clear` only after a run has stopped and its control
files are no longer needed.

`megatron_env.sh` uses the `build_lxc`/`build_lxc_hip` layout by default and
accepts the public library paths above. It does not load `env.sh`, select a
network plugin, change model arguments, or set a device mask. Source it only
in bypass training workers, not a migration or MPI supervisor. See the
existing-job integration section for the primary usage.

## Llama training and checkpoint validation scripts

The retained scripts in `Megatron-LM/examples/llama/` provide training launchers
and checkpoint save/load checks. Checkpoint restart is a baseline, not a test
of FTCCL survivor recovery or migration.

| Script | Role and current validation scope |
| --- | --- |
| `run_ckpt_benchmark.sh` | Slurm wrapper selecting a model launcher. Requires `--partition` and `--nodes`; accepts `--model`, `--parallel-mode`, `--ckpt-mode`, and `--checkpoint_path`. `--` forwards model arguments. `--dry-run` writes and prints a job script without submitting; `--submit` allocates resources and starts training. |
| `run_llama70B.sh` | MPI launcher: `<hostfile> <node_num> [training options]`; forwards checkpoint and topology options to `train_llama70B.sh`. |
| `train_llama70B.sh` | Worker entry: `<master_host> <master_port> [options]`, with ranks supplied by MPI. Implements `--ckpt-mode=none|save|load`, DP/HSDP, checkpoint format and optimizer/RNG options. |
| `run_llama405B.sh` | MPI launcher with the same hostfile/node-count interface, forwarding options to `train_llama405B.sh`. Requires a model-sized allocation. |
| `train_llama405B.sh` | 405B worker with DP/HSDP and checkpoint save/load options. Do not assume every 70B-specific option is implemented here. |
| `run_llama8B.sh` | Existing 8B training launcher. It does not forward the general checkpoint options supported by the 70B/405B launchers. |
| `train_llama8B.sh` | 8B training worker; checkpoint save/load is not enabled. Use the 70B/405B checkpoint-capable entries for save/load validation. |
| `run_dp_ftccl.sh` | Legacy DP wrapper referencing the removed `scripts/run_megatron_real_kill_demo.py`. Not a current validation entry; use the shared DP/HSDP bypass scripts documented above. |
| `train_dp_ftccl.sh` | Legacy DP training worker. Does not wire checkpoint save/load; retained separately from the current shared DP/HSDP workflow. |
| `launch_with_binding.sh` | Worker device/NUMA binding helper: `<local_rank> <command> [args...]`. Hardcodes an eight-device order and NUMA map; it is not hardware-independent. |

### Prerequisites and non-training checks

Activate a compatible Python/DTK/MPI environment before launching. The
launchers inherit `PATH` and `LD_LIBRARY_PATH`; they do not activate a named
Conda environment or load a private installation path. The 70B/405B workers
require Transformer Engine and FlashAttention. Repository and worker paths
are derived from the script location, so every node needs the checkout at
the same absolute path.

| Setting | Meaning |
| --- | --- |
| `LLAMA_ENV_SH` | Optional absolute path to a site environment script. Loaded in the MPI launcher and each worker, and in generated Slurm jobs. Leave unset to inherit the configured environment. Keep it safe to source more than once. |
| `LLAMA_DATA_PATH`, `LLAMA_TOKENIZER_PATH` | Dataset prefix and tokenizer directory. Both default to `MOCK` for functional checks; set both for real-data runs. |
| `LLAMA_LOG_DIR` | Log directory for the 8B/70B/405B MPI launchers; defaults to `examples/llama/logs`. |
| `LLAMA_LAUNCH_WITH_BINDING` | Optional absolute path to a binding wrapper accepting `<local_rank> <command> [args...]`. The bundled default uses a fixed eight-device/NUMA layout; provide a wrapper matching your allocation when that layout is inappropriate. |
| `FTCCL_ROOT` | Optional root override for Slurm run outputs and the legacy DP wrapper; otherwise inferred from the checkout. |

For example, configure a shared site environment and real data only when
needed (replace these illustrative paths with your installation):

```bash
export LLAMA_ENV_SH=/shared/config/training-env.sh
export LLAMA_DATA_PATH=/shared/data/train_text_document
export LLAMA_TOKENIZER_PATH=/shared/models/tokenizer
export LLAMA_LAUNCH_WITH_BINDING=/shared/config/bind-worker.sh
```

These training scripts do not automatically enable FTCCL; use the existing-job
integration instructions when attaching its recovery runtime. The Slurm
template requests `dcu:8` per node; check that resource convention against
your scheduler, or use the MPI hostfile launcher for an existing allocation.

From the repository root, the following only parses Shell syntax and prints
help; it does not submit a job or run training:

```bash
(
  set -e
  for script in Megatron-LM/examples/llama/*.sh; do
    bash -n "$script"
  done
  bash Megatron-LM/examples/llama/run_ckpt_benchmark.sh --help
)
```

Syntax/help checks do not validate imports, devices, checkpoint contents or
recovery. Even `--dry-run` creates a directory and job file under the wrapper's
configured root; it is not a read-only check.

### Save, load and resume validation

The following runs a checkpoint save followed by a separate load/resume job.
Start in the repository root with the environment and binding configured as
above. These commands start training. Set `HOSTFILE` to an
absolute allocation hostfile and `NODES` to its selected node count. Preserve a
working model/topology/batch configuration in `CKPT_ARGS`; the options below
select the DP checkpoint baseline. Without model overrides the launcher uses
70B defaults, so the allocation must fit that model and topology. Hostfile
slots must be uniform, and batch size must be compatible with the DP size.

```bash
cd Megatron-LM/examples/llama
: "${HOSTFILE:?Set an absolute allocation hostfile}"
: "${NODES:?Set the allocated node count}"
CKPT_RUN_ROOT=$(mktemp -d "$PWD/ckpt-validation.XXXXXX")
CKPT_PATH="$CKPT_RUN_ROOT/checkpoint"
CKPT_ARGS=(
  --parallel-mode=dp --ckpt-format=torch_dist
  --eval-iters=0 --eval-interval=1000000
)

LLAMA_LOG_DIR="$CKPT_RUN_ROOT/save-logs" \
  bash run_llama70B.sh "$HOSTFILE" "$NODES" "${CKPT_ARGS[@]}" \
  --checkpoint_path="$CKPT_PATH" --ckpt-mode=save \
  --train-iters=2 --save-interval=2 && \
LLAMA_LOG_DIR="$CKPT_RUN_ROOT/load-logs" \
  bash run_llama70B.sh "$HOSTFILE" "$NODES" "${CKPT_ARGS[@]}" \
  --checkpoint_path="$CKPT_PATH" --ckpt-mode=load --train-iters=3
```

Both runs must use the same shared checkpoint path, model, parallelism and
optimizer configuration. Loading restores the saved iteration counter: after
saving iteration 2, `--train-iters=3` requests a subsequent iteration, not three
additional iterations. Do not delete the saved checkpoint between runs.
For HSDP, configure the supported FSDP format, sharding strategy and
`--num-distributed-optimizer-instances` consistently in both runs. When using
the 70B `torch` format, retain `--use-dist-ckpt` (the current 70B worker enables
it by default for that format). Do not blindly copy these settings to 405B.

Accept a save/load check only when logs show `successfully saved checkpoint`
at the requested iteration, all expected checkpoint shards/metadata exist,
and the second run reports `successfully loaded checkpoint` from that exact
path and completes a later training iteration without rank errors. An exit
code, a created directory or a load message alone is insufficient. Compare
post-load loss/state with a matched uninterrupted control if claiming
numerical restart equivalence.

For full-state checkpoint cost comparisons, save and restore optimizer and
RNG state, and keep fully parallel checkpoint save enabled. Do not add
`--no-save-optim`, `--no-load-optim`, `--no-save-rng`, `--no-load-rng` or
`--no-ckpt-fully-parallel-save` to only one side of a comparison. Record the
model, allocation, format, checkpoint size and save/load timing; these checks
do not establish fault-recovery latency or paper-scale performance by themselves.

## Tests

Run the targeted recovery and launcher regression tests inside the DCU runtime:

```bash
source env.sh
export MEGATRON_SKIP_UNIFIED_MEMORY_BUILD=1
cd ftccl_midware_dcu

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q \
  tests/test_runtime_environment.py \
  tests/test_llama_launch_paths.py \
  tests/test_hsdp_recovery_state.py \
  tests/test_hsdp_runtime_dispatch.py \
  tests/test_hsdp_real_kill_launcher.py \
  tests/test_hsdp_e2e_launcher.py \
  tests/test_dp_real_kill_launcher.py \
  tests/test_migration.py \
  tests/test_migration_fault.py \
  tests/test_migration_multinode.py
```

CAR's no-training suite additionally covers its policy, measurements, actual
file-coordination protocol, launch environment and installed pretrain wrapper
(device/model operations are replaced with test doubles):

```bash
FTCCL_ENABLE=0 MEGATRON_SKIP_UNIFIED_MEMORY_BUILD=1 \
  PYTHONPATH="$MEGATRON_HOME${PYTHONPATH:+:${PYTHONPATH}}" \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_car*.py
```

Unit/launcher tests do not replace the real-DCU demo and E2E runs above.

## Recovery semantics and validation scope

Bypass removes a valid complete replica, rebuilds the surviving communication
and training groups, restores state, and continues with a smaller world.
Removal must respect optimizer-shard and model-parallel dependencies; it is
not always a single physical rank. Migration instead replaces one planned
failed rank at fixed world size using a committed training-state snapshot.
Both documented fault workflows require rank 0 to remain alive.

The small-model bypass demo and E2E have been validated on one DCU node with
four ranks and one two-rank replica failure. Migration has single-node
control-versus-fault full-state/loss validation. These results do not establish
arbitrary node-power-loss recovery, multi-failure migration, or multi-node
bypass correctness. The migration demo currently restricts TP/PP/CP/EP to 1.

## Reproducing paper experiments

Record the Git commit and local diff, allocation and generated hostfiles,
model/topology, batch and optimizer settings, random seed, failure placement,
and complete per-rank logs. Use matched configurations for compared systems
and retain the acceptance evidence described above.

Do not equate a launcher PASS marker with performance validation. In
particular, bypass `recovery_latency` measures the interval from confirmed
victim exit/trigger publication to `recovery_ready`, not the time to the first
successful post-failure optimizer step. Small mock-data examples are
functional checks, not paper-scale performance results.

## License

The bundled RCCL and Megatron-LM components retain their respective upstream
licenses. See `custom-rccl-dtk-26.04/LICENSE.txt` and `Megatron-LM/LICENSE`.
