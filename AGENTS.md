# Repository Guidelines

## Project Structure & Module Organization

This repository is a C/CUDA implementation of NCCL-style GPU communication primitives. Core library code lives in `src/`, with transport code under `src/transport/`, device runtime code under `src/device/` and `src/nccl_device/`, plugins under `src/plugin/`, and supporting modules such as `src/graph/`, `src/misc/`, `src/rma/`, and `src/scheduler/`. Public CMake packaging files are in `cmake/`; shared make fragments are in `makefiles/`. Contributor extensions and experiments are in `contrib/` and `exp/`. Runnable examples and example tests live under `docs/examples/`.

## Build, Test, and Development Commands

- `make -j src.build`: builds the library into `build/`.
- `make src.build CUDA_HOME=/path/to/cuda`: builds with a non-default CUDA installation.
- `make -j src.build NVCC_GENCODE="-gencode=arch=compute_90,code=sm_90"`: limits CUDA architecture targets.
- `make examples`: builds examples in `docs/examples/` against the local build.
- `make -C docs/examples test NCCL_HOME=$(pwd)/build`: builds and runs example tests where supported by the local GPU/MPI environment.
- `make clean`: removes generated build outputs for repository make targets.

Broader performance and correctness tests are maintained separately in `NVIDIA/nccl-tests`.

## Core Agent Rules

Behavioral guidelines to reduce common LLM coding mistakes. Merge with project-specific instructions as needed.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" -> "Write tests for invalid inputs, then make them pass"
- "Fix the bug" -> "Write a test that reproduces it, then make it pass"
- "Refactor X" -> "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] -> verify: [check]
2. [Step] -> verify: [check]
3. [Step] -> verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

---

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.

