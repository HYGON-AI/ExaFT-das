# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Exercise the verified Hygon Bridge recipe alone, through FTCCL, and on resume."""

import importlib.metadata
import json
import logging
import os
from pathlib import Path
import re
import runpy
import shlex
import subprocess
import sys


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
STRATEGY_MODULE = "ftccl_megatron_patch.recovery_strategies.Dynamic_Checkpoint.strategy"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def record_worker(entry, arguments):
    # The verified gfx936 environment uses Core's Apex fallback for the optimizer.
    import transformer_engine.pytorch

    sys.modules["transformer_engine.pytorch.optimizers"] = None
    import torch
    import megatron.bridge
    import megatron.core
    import nvidia_resiliency_ext
    from megatron.bridge.training.checkpointing import DefaultCheckpointManager
    from megatron.core.optimizer import Adam

    logging.basicConfig(level=logging.INFO)
    logging.getLogger("nvidia_resiliency_ext.checkpointing.async_ckpt.filesystem_async").setLevel(logging.DEBUG)

    saves, loads = [], []
    native_save = DefaultCheckpointManager.save
    native_load = DefaultCheckpointManager.load

    def observe_save(manager, ctx, callback_manager):
        native_save(manager, ctx, callback_manager)
        queue = ctx.state.async_calls_queue
        caller = queue.persistent_caller
        strategy = manager.checkpointing_context["save_strategy"]
        writer_strategy = getattr(strategy, "base_strategy", strategy)
        saves.append({
            "step": ctx.state.train_state.step,
            "manager": type(manager).__name__,
            "save_interval": ctx.state.cfg.checkpoint.save_interval,
            "strategy_cpu_shm": writer_strategy.cpu_shm_mode,
            "queue_cpu_shm": queue.cpu_shm_mode,
            "worker_cpu_shm": caller.cpu_shm_mode,
            "worker_pid": caller.process.pid,
        })

    def observe_load(manager, ctx):
        result = native_load(manager, ctx)
        loads.append({
            "step": ctx.state.train_state.step,
            "consumed_train_samples": ctx.state.train_state.consumed_train_samples,
            "optimizer_present": ctx.optimizer is not None,
            "load_rng": ctx.state.cfg.checkpoint.load_rng,
        })
        return result

    DefaultCheckpointManager.save = observe_save
    DefaultCheckpointManager.load = observe_load
    sys.argv = [entry, *arguments]
    try:
        runpy.run_path(entry, run_name="__main__")
    finally:
        libraries = sorted({
            line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
            if any(part in line for part in ("librccl.so", "libamdhip64.so", "libgalaxyhip.so", "libftccl_midware.so"))
        })
        integration = sys.modules.get(STRATEGY_MODULE)
        write_json(Path(os.environ["FTCCL_BRIDGE_SMOKE_REPORT"]), {
            "bridge": {"path": megatron.bridge.__file__, "version": megatron.bridge.__version__},
            "core": {"path": megatron.core.__file__, "version": megatron.core.__version__},
            "nvrx": {"path": nvidia_resiliency_ext.__file__,
                     "version": importlib.metadata.version("nvidia-resiliency-ext")},
            "pytorch": {"path": torch.__file__, "version": torch.__version__, "hip": torch.version.hip},
            "rccl_version": torch.cuda.nccl.version(),
            "libraries": libraries,
            "ftccl_strategy": integration.__file__ if integration else None,
            "legacy_ftccl_modules": [
                name for name in sys.modules if name.startswith((
                    "dcu_megatron", "ftccl_megatron_patch.installer", "ftccl_megatron_patch.runtime"
                ))
            ],
            "optimizer": Adam.__module__,
            "saves": saves,
            "loads": loads,
        })


def run_case(run_dir, interpreter, native_entry, recipe, label, steps, save_steps):
    case = run_dir / label
    case.mkdir()
    resume = label == "resume"
    checkpoint_dir = (run_dir / "ftccl" if resume else case) / "checkpoints"
    overrides = [
        "train.global_batch_size=4", "train.micro_batch_size=1", "model.seq_length=512",
        "dataset.seq_length=512", "dataset.num_workers=0", "model.cross_entropy_loss_fusion=false",
        "model.apply_rope_fusion=false", "validation.eval_iters=0", "validation.eval_interval=10000",
        "scheduler.lr_warmup_iters=2", "scheduler.lr_decay_iters=6", "rng.seed=1234",
        "checkpoint.ckpt_format=torch_dist", "checkpoint.async_save=true",
        "checkpoint.fully_parallel_save=true", "checkpoint.most_recent_k=1",
        "checkpoint.save_optim=true", "checkpoint.save_rng=true", "checkpoint.load_optim=true", "checkpoint.load_rng=true",
        "checkpoint.save_interval=2", f"checkpoint.save={checkpoint_dir}",
        f"checkpoint.load={checkpoint_dir if resume else 'null'}",
        "logger.log_interval=1", "logger.tensorboard_dir=null", f"train.train_iters={steps}",
    ]
    native = label == "native"
    entry = ([str(interpreter), str(native_entry)] if native else [
        "bash", str(SCRIPTS / "run_megatron_hsdp_multinode.sh"), "--recovery-strategy", "Dynamic_Checkpoint"
    ])
    command = [
        sys.executable, "-u", "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=1",
        "--no-python", *entry, str(recipe), "--config-file", str(run_dir / "empty.yaml"), *overrides,
    ]
    write_json(case / "command.json", command)
    report_path = case / "dependencies.json"
    env = dict(os.environ, PYTHON_EXEC=str(interpreter), FTCCL_BRIDGE_SMOKE_REPORT=str(report_path))
    with (case / "training.log").open("w") as output:
        subprocess.run(command, env=env, stdout=output, stderr=subprocess.STDOUT, check=True)
    report = json.loads(report_path.read_text())
    train_log = (case / "training.log").read_text()
    committed = [int(step) for step in re.findall(r"successfully saved checkpoint from iteration\s+(\d+)", train_log)]
    assert committed == save_steps, (label, committed, save_steps)
    assert [record["step"] for record in report["saves"]] == save_steps, report["saves"]
    for saved in report["saves"]:
        assert saved["manager"] == ("DefaultCheckpointManager" if native else "DynamicCheckpointManager"), saved
        assert saved["save_interval"] == 2 and saved["worker_pid"] > 0, saved
        assert all(saved[name] for name in ("strategy_cpu_shm", "queue_cpu_shm", "worker_cpu_shm")), saved
    assert report["optimizer"].startswith("apex."), report["optimizer"]
    assert "D2H'd" in train_log and "shm tensors" in train_log, label
    assert bool(report["ftccl_strategy"]) == (not native) and not report["legacy_ftccl_modules"], report
    latest = checkpoint_dir / f"iter_{steps:07d}"
    assert (latest / ".metadata").is_file() and list(latest.glob("*.distcp")), latest
    assert (latest / "train_state.pt").is_file(), latest
    assert int((checkpoint_dir / "latest_checkpointed_iteration.txt").read_text()) == steps, latest
    if resume:
        assert report["loads"] == [{"step": 4, "consumed_train_samples": 16, "optimizer_present": True, "load_rng": True}]
    else:
        assert not report["loads"], report["loads"]
    print(f"{label}: saves={committed} loads={report['loads']}", flush=True)
    return report


def main(run_dir, native_entry, recipe):
    interpreter = run_dir / "capture-worker"
    bootstrap = shlex.join([sys.executable, str(Path(__file__).resolve()), "--capture-worker"])
    interpreter.write_text(f'#!/bin/sh\nexec {bootstrap} "$@"\n')
    interpreter.chmod(0o700)
    (run_dir / "empty.yaml").write_text("{}\n")
    native = run_case(run_dir, interpreter, native_entry, recipe, "native", 4, [2, 4])
    integrated = run_case(run_dir, interpreter, native_entry, recipe, "ftccl", 4, [2, 4])
    resumed = run_case(run_dir, interpreter, native_entry, recipe, "resume", 6, [6])
    for integrated_case in (integrated, resumed):
        for dependency in ("bridge", "core", "nvrx", "pytorch", "rccl_version"):
            assert integrated_case[dependency] == native[dependency], (dependency, integrated_case[dependency])
        assert [path for path in integrated_case["libraries"] if "libftccl_midware.so" not in path] == native["libraries"]
        if os.environ.get("FTCCL_BRIDGE_MIDWARE_LIBRARY"):
            assert any("libftccl_midware.so" in path for path in integrated_case["libraries"])
    write_json(run_dir / "result.json", {
        "status": "PASS", "native_saved_steps": [2, 4], "ftccl_saved_steps": [2, 4],
        "ftccl_resume_from": resumed["loads"][0], "ftccl_saved_after_resume": [6],
    })
    print("FTCCL_DYNAMIC_CHECKPOINT_BRIDGE_SMOKE_PASS", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--capture-worker":
        record_worker(sys.argv[2], sys.argv[3:])
    else:
        main(*(Path(arg) for arg in sys.argv[1:]))
