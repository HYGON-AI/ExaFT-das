# ExaFT HSDP Large-Scale Data Tests

This directory contains thin measurement wrappers for HSDP end-to-end tests.

The scripts do not define topology, model size, inner/outer, iteration count, or
training parameters. Those values remain controlled by the caller through the
existing `EXAFT_*` environment variables or extra arguments passed through to
`exaft_midware_hcu/scripts/run_megatron_hsdp_e2e.sh`.

## Tests

- `run_bypass_recovery_speed.sh`
  - Measures large-scale bypass recovery speed.
  - Calls the end-to-end entrypoint with `--mode real-kill --recovery-strategy bypass`.
  - Reports trigger-to-`recovery_ready.N` timing when the run reaches recovery.

- `run_communicator_build_time.sh`
  - Measures large-scale communicator establishment time.
  - Calls the end-to-end entrypoint with `--mode no-kill`.
  - Reports start-to-`middleware_ready` timing when the marker is present.

## Output

All output goes under:

```text
datatest/result/
```

Each run creates:

```text
datatest/result/<timestamp>_<test_name>/
├── context.env
├── stage.log
├── metrics.json
└── metrics.tsv
```

`context.env` records the command and relevant environment variables. The metrics
files summarize wall-clock time, Slurm context, generated sync/log directories,
marker mtimes, communicator setup timing, bypass recovery timing, and key
recovery markers parsed from existing end-to-end logs.
