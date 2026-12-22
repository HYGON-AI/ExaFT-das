# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Inject one SIGKILL at an observed native checkpoint boundary."""

import builtins
from functools import lru_cache, wraps
import inspect
import json
import os
from pathlib import Path
import signal
import threading
import time
from unittest.mock import patch


@lru_cache(maxsize=1)
def scenario():
    attempt = int(os.environ.get("TORCHELASTIC_RESTART_COUNT", "0"))
    if source := os.environ.get("FTCCL_TEST_FAULT_PLAN"):
        cases = json.loads(Path(source).read_text())
        assert [row["generation"] for row in cases] == list(range(len(cases))), cases
        return cases[attempt] if attempt < len(cases) else None
    phase = os.environ.get("FTCCL_TEST_FAULT")
    if phase and attempt == 0:
        return {"phase": phase, "rank": int(os.environ["FTCCL_TEST_VICTIM"]),
                "step": 3 if phase == "step" else 4, "drain_step": 2,
                "durable_step": 4 if phase == "committed" else 2}
    return None


def selected():
    case = scenario()
    return case["phase"] if case and case["rank"] == int(os.environ["RANK"]) else None


def selected_step(phase, step):
    return selected() == phase and scenario().get("step") in (None, step)


def inject(phase, step, victim, **fields):
    root = Path(os.environ["FTCCL_DYNAMIC_RECOVERY_DIR"])
    previous = json.loads((root / "latest-committed.json").read_text())["step"]
    required = scenario().get("durable_step")
    assert previous > 0 and (required is None or previous == required), (phase, previous, required)
    attempt = int(os.environ["TORCHELASTIC_RESTART_COUNT"])
    name = f"injection.g{attempt}.json" if os.environ.get("FTCCL_TEST_FAULT_PLAN") else "injection.json"
    receipt = root.parent / name
    with receipt.open("x") as stream:
        json.dump({"phase": phase, "step": step, "prior_durable_step": previous, "generation": attempt,
                   "rank": int(os.environ["RANK"]), "pid": victim, "signal": "SIGKILL",
                   "wall_ns": time.time_ns(), **fields}, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.kill(victim, signal.SIGKILL)


class InstrumentedFile:
    def __init__(self, path, mode, *, delay, inject_fault):
        self.file = builtins.open(path, mode)
        self.path = str(path)
        self.delay = delay
        self.inject_fault = inject_fault

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return self.file.__exit__(*args)

    def __getattr__(self, name):
        return getattr(self.file, name)

    def write(self, data):
        if self.delay:
            time.sleep(self.delay)
            self.delay = 0
        count = self.file.write(data)
        if count and self.inject_fault:
            self.file.flush()
            inject("write", scenario()["step"], int(os.environ["FTCCL_TEST_TRAINER_PID"]), writer_pid=os.getpid(),
                   file=self.path, bytes_written=self.file.tell())
            # Remain in the real writer until the production launcher stops this session.
            threading.Event().wait(90)
            raise RuntimeError("checkpoint writer outlived its failed trainer")
        return count


def open_for_fault(path, mode="r", **kwargs):
    if mode == "wb" and Path(path).suffix == ".distcp":
        delay = float(os.environ.get("FTCCL_TEST_WRITE_DELAY", "0"))
        fault = selected() == "write" and f"iter_{scenario()['step']:07d}" in Path(path).parts
        if fault or delay:
            return InstrumentedFile(path, mode, delay=delay, inject_fault=fault)
    return builtins.open(path, mode, **kwargs)


def install_fault_hooks(train, checkpointing, torch):
    case = scenario()
    drain = case.get("drain_step") if case else None
    # Make the prior checkpoint available before testing the new one.
    original_decide = train.checkpoint_and_decide_exit
    signature = inspect.signature(original_decide)

    def decide(*args, **kwargs):
        result = original_decide(*args, **kwargs)
        args = signature.bind(*args, **kwargs).arguments
        if args["state"].train_state.step == drain:
            args["checkpoint_manager"].finalize_async_saves(state=args["state"], blocking=True)
        return result

    if drain is not None:
        train.checkpoint_and_decide_exit = decide

    def target_directory(directory):
        return Path(directory).name == f"iter_{case['step']:07d}"

    if selected() == "d2h":
        from nvidia_resiliency_ext.checkpointing.async_ckpt.filesystem_async import FileSystemWriterAsync

        original_prepare = FileSystemWriterAsync.prepare_write_data
        original_copy = torch.Tensor.copy_

        def copy(target, source, *args, **kwargs):
            result = original_copy(target, source, *args, **kwargs)
            if target.device.type == "cpu" and target.is_shared() and source.is_cuda:
                inject("d2h", case["step"], os.getpid(), copied_tensor_bytes=target.nbytes)
            return result

        def prepare(writer, *args, **kwargs):
            if target_directory(writer.checkpoint_dir):
                with patch.object(torch.Tensor, "copy_", copy):
                    return original_prepare(writer, *args, **kwargs)
            return original_prepare(writer, *args, **kwargs)

        FileSystemWriterAsync.prepare_write_data = prepare

    if selected() == "write" or float(os.environ.get("FTCCL_TEST_WRITE_DELAY", "0")):
        from nvidia_resiliency_ext.checkpointing.async_ckpt.filesystem_async import FileSystemWriterAsync

        os.environ["FTCCL_TEST_TRAINER_PID"] = str(os.getpid())
        original_writer = FileSystemWriterAsync.__init__

        @wraps(original_writer)
        def writer_init(writer, *args, **kwargs):
            kwargs["open_file"] = open_for_fault
            original_writer(writer, *args, **kwargs)

        FileSystemWriterAsync.__init__ = writer_init

    if selected() == "precommit":
        from nvidia_resiliency_ext.checkpointing.async_ckpt import state_dict_saver

        original_finalize = state_dict_saver.save_state_dict_async_finalize

        def finalize(writer, *args, **kwargs):
            directory = Path(writer.checkpoint_dir)
            if target_directory(directory):
                files = {path.name: path.stat().st_size for path in directory.glob("*.distcp")}
                assert files and all(files.values()), files
                assert not (directory / "train_state.pt").exists()
                inject("precommit", case["step"], os.getpid(), finished_files=files)
            return original_finalize(writer, *args, **kwargs)

        state_dict_saver.save_state_dict_async_finalize = finalize

    if selected() == "tracker":
        original_copy = checkpointing.shutil.copy
        original_open = builtins.open

        def copy_tracker(source, target, *args, **kwargs):
            if not target_directory(Path(source).parent) or Path(target).name != "latest_train_state.pt":
                return original_copy(source, target, *args, **kwargs)

            def open_tracker(file, mode="r", *open_args, **open_kwargs):
                stream = original_open(file, mode, *open_args, **open_kwargs)
                if file == target and mode == "wb":
                    assert os.fstat(stream.fileno()).st_size == 0
                    inject("tracker", case["step"], os.getpid(), tracker_file=str(file), tracker_bytes=0)
                return stream

            with patch.object(builtins, "open", open_tracker):
                return original_copy(source, target, *args, **kwargs)

        checkpointing.shutil.copy = copy_tracker
