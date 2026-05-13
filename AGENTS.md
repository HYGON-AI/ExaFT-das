# Repository Guidelines

## Project Structure & Module Organization

This repository is a C/CUDA implementation of NCCL-style GPU communication primitives. Core library code lives in `src/`, with transport code under `src/transport/`, device runtime code under `src/device/` and `src/nccl_device/`, plugins under `src/plugin/`, and supporting modules such as `src/graph/`, `src/misc/`, `src/rma/`, and `src/scheduler/`. Public CMake packaging files are in `cmake/`; shared make fragments are in `makefiles/`. Contributor extensions and experiments are in `contrib/` and `exp/`. Runnable examples and example tests live under `docs/examples/`.

## Core Agent Rules

Before making changes, read `../agent.md`. It contains shared rules that apply across all projects and should be treated as the baseline for this repository: state assumptions, ask when requirements are ambiguous, prefer the simplest working change, edit only files required by the task, and define verifiable success criteria before implementation.

## Build, Test, and Development Commands

- `make -j src.build`: builds the library into `build/`.
- `make src.build CUDA_HOME=/path/to/cuda`: builds with a non-default CUDA installation.
- `make -j src.build NVCC_GENCODE="-gencode=arch=compute_90,code=sm_90"`: limits CUDA architecture targets.
- `make examples`: builds examples in `docs/examples/` against the local build.
- `make -C docs/examples test NCCL_HOME=$(pwd)/build`: builds and runs example tests where supported by the local GPU/MPI environment.
- `make clean`: removes generated build outputs for repository make targets.

Broader performance and correctness tests are maintained separately in `NVIDIA/nccl-tests`.

## Coding Style & Naming Conventions

Use 2-space indentation, no tabs, Linux line endings, and keep lines near 100 characters. Match surrounding C/CUDA style and use K&R-style braces. Name functions and variables with NCCL-style camel case such as `ncclFooBar`, structs/types as `ncclFooBar`, and macros/constants as `UPPER_CASE_WITH_UNDERSCORES`. Guard NCCL, CUDA, system, and pthread calls with existing `NCCLCHECK`, `CUDACHECK`, `SYSCHECK`, and related macros. Allocate through NCCL helpers such as `ncclCalloc()` in core code.

Formatting for `src/` is provided by `make -C src format`, which downloads and runs `astyle` with repository options.

## Testing Guidelines

There is no single in-tree unit test suite. Validate changes by building `src.build`, running relevant `docs/examples` tests, and using `nccl-tests` for communication behavior and performance. For `contrib/nccl_ep`, build targeted binaries with `make -C contrib/nccl_ep`; use `MPI=1` when MPI-dependent `ep_test` or `ep_bench` coverage is needed. Document GPU count, CUDA version, fabric, and MPI assumptions in test notes.

## Commit & Pull Request Guidelines

Recent history uses short imperative subjects, often scoped with prefixes such as `[NCCL EP]`. Keep the first line concise, then explain problem, solution, and limitations when needed. Sign commits with `git commit -s` to satisfy DCO requirements. Pull requests should stay focused, link issues for substantial changes, describe validation performed, include performance data for optimizations, and call out public API or architecture-specific impacts.
