# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Opt-in observations of the native Bridge/NVRx CPU SHM checkpoint path."""

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial, wraps
from hashlib import sha256
from importlib import import_module
import inspect
import json
import logging
import os
from pathlib import Path
import socket
from statistics import median
from threading import Condition, Thread
import time
from uuid import uuid4


_LOG = logging.getLogger(__name__)
_DIRECTORY = "FTCCL_DYNAMIC_PROFILE_DIR"
_RESERVE = "FTCCL_DYNAMIC_PROFILE_RESERVE_BYTES"


@dataclass(frozen=True)
class _Journal:
    directory: Path
    run: str
    generation: int
    rank: int
    world: int
    host: str
    pid: int

    def record(self, event, *, stream="trainer", **data):
        record = dict(event=event, run=self.run, generation=self.generation, rank=self.rank,
                      world=self.world, host=self.host, wall_ns=time.time_ns(), **data)
        try:
            launch = sha256(self.run.encode()).hexdigest()[:16]
            path = self.directory / f"{launch}.g{self.generation}.r{self.rank}.{self.pid}.{stream}.jsonl"
            with path.open("a", encoding="utf-8") as output:
                output.write(json.dumps(record, separators=(",", ":")) + "\n")
        except OSError as error:
            _LOG.warning("Dynamic_Checkpoint profile event %s unavailable: %s", event, error)


class _ExposureWriter:
    """Coalesce observations while the last history write waits on storage."""

    def __init__(self, write):
        self.write = write
        self.condition = Condition()
        self.pending = None
        self.finished = False
        self.thread = Thread(target=self._run, name="ftccl-risk-exposure", daemon=True)
        self.thread.start()

    def submit(self, exposure):
        with self.condition:
            self.pending = exposure
            self.condition.notify()

    def _run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.pending is not None or self.finished)
                exposure, self.pending = self.pending, None
            if exposure is None:
                return
            try:
                self.write(*exposure)
            except OSError as error:
                _LOG.warning("Unable to persist Dynamic_Checkpoint training exposure: %s", error)

    def close(self):
        with self.condition:
            self.finished = True
            self.condition.notify()
        self.thread.join(timeout=0.25)
        if self.thread.is_alive():
            _LOG.warning("Dynamic_Checkpoint shutdown did not wait for stalled risk history storage")


@dataclass
class _Save:
    step: int
    request: str
    persistent: bool
    writer: object = None
    events: list = field(default_factory=list)


def _worker_call(journal, request, stage, function, *args, **kwargs):
    # This top-level function survives NVRx's multiprocessing spawn.
    journal.record(f"{stage}_begin", stream="writer", request=request, at=time.monotonic_ns())
    start = time.monotonic_ns()
    ok = False
    try:
        result = function(*args, **kwargs)
        ok = True
        return result
    finally:
        journal.record(f"{stage}_end", stream="writer", request=request, start=start,
                       end=time.monotonic_ns(), ok=ok)


def _memory_budget(reserve):
    values = {"reserve_bytes": reserve}
    try:
        with open("/proc/meminfo", encoding="ascii") as source:
            for line in source:
                if line.startswith("MemAvailable:"):
                    values["system_available_bytes"] = int(line.split()[1]) * 1024
                    break
        shm = os.statvfs("/dev/shm")
        values.update(shm_capacity_bytes=shm.f_blocks * shm.f_frsize,
                      shm_available_bytes=shm.f_bavail * shm.f_frsize)
    except (OSError, ValueError):
        return values

    # Docker generally mounts its own cgroup root. Bare metal may use a subtree.
    try:
        cgroup = Path("/sys/fs/cgroup")
        with open("/proc/self/cgroup", encoding="ascii") as source:
            group = next((line.split(":", 2)[2].strip() for line in source if line.startswith("0::")), None)
        if group is not None:
            directory = cgroup / group.lstrip("/")
            for path in (directory, *directory.parents):
                if path != cgroup and cgroup not in path.parents:
                    break
                if not (path / "memory.max").is_file():
                    continue
                limit = (path / "memory.max").read_text().strip()
                if limit != "max":
                    free = int(limit) - int((path / "memory.current").read_text())
                    values["cgroup_available_bytes"] = min(free, values.get("cgroup_available_bytes", free))
        else:
            directory = cgroup / "memory"
            limit = int((directory / "memory.limit_in_bytes").read_text())
            if limit < 1 << 60:
                values["cgroup_available_bytes"] = limit - int((directory / "memory.usage_in_bytes").read_text())
    except (OSError, ValueError):
        # A missing limit is allowed on hosts without a memory controller.
        # Read errors on a visible limit must leave the budget unknown.
        return values
    capacities = [values[key] for key in ("system_available_bytes", "shm_available_bytes") if key in values]
    if len(capacities) == 2:
        capacities.append(values.get("cgroup_available_bytes", min(capacities)))
        values["budget_bytes"] = max(0, min(capacities) - reserve)
    return values


def _observed_buffers(writer, cache):
    """Return storage identities and sizes, without keeping tensors alive."""
    if writer is None:
        return {}, {}, False
    pid = os.getpid()
    cached, inflight = {}, {}
    complete = True
    try:
        maps = []
        with open("/proc/self/maps", encoding="ascii", errors="replace") as source:
            for line in source:
                if "/dev/shm/" in line or "/memfd:" in line:
                    addresses, _, offset, device, inode, _ = line.split(maxsplit=5)
                    start, end = (int(value, 16) for value in addresses.split("-"))
                    maps.append((start, end, int(offset, 16), device, inode))

        def tensors(target, entries):
            nonlocal complete
            if not entries:
                return
            for tensor in entries[1]:
                storage = tensor.untyped_storage()
                if storage.device.type != "cpu":
                    complete = False
                    continue
                size, pointer = storage.nbytes(), storage.data_ptr()
                if not size:
                    continue
                identity = f"private:{pid}:{pointer}"
                if tensor.is_shared():
                    for start, end, offset, device, inode in maps:
                        if start <= pointer < end and inode != "0":
                            identity = f"shm:{device}:{inode}:{offset + pointer - start}"
                            break
                    else:
                        complete = False
                        continue
                target[identity] = max(size, target.get(identity, 0))

        for entries in cache.values():
            tensors(cached, entries)
        current = writer.cached_tensor_data
        identifier = writer.consistent_data_identifier
        if current is None and identifier is not None:
            # NVRx resends just the identifier when the next write reuses CPU SHM.
            current = cache.get(identifier.key)
        tensors(inflight, current)
        tensors(inflight, writer.uncached_tensor_data)
        byte_io = writer.byte_io_data
        if byte_io:
            for buffer in byte_io[1]:
                with buffer.getbuffer() as view:
                    inflight[f"bytes:{pid}:{id(buffer)}"] = view.nbytes
    except (AttributeError, OSError, TypeError, ValueError, RuntimeError):
        complete = False
    return {key: value for key, value in cached.items() if key.startswith("shm:")}, inflight, complete


def _checkpoint_size(directory):
    try:
        if directory is None:
            return None
        path = Path(directory)
        if not path.is_dir():
            return None
        files = {p for p in path.rglob("*") if p.is_file() and not p.is_symlink()}
        return sum(p.stat().st_size for p in files) if files else None
    except OSError:
        return None


@contextmanager
def profile_from_environment(*, risk_history=None, exposure_every_steps=1):
    directory = os.environ.get(_DIRECTORY)
    if not directory:
        yield
        return
    path = Path(directory).resolve()
    path.mkdir(parents=True, exist_ok=True)
    reserve = int(os.environ.get(_RESERVE, 2 * 1024**3))
    if reserve < 0:
        raise ValueError(f"{_RESERVE} must be nonnegative")
    journal = _Journal(path, os.environ.get("TORCHELASTIC_RUN_ID") or uuid4().hex,
                       int(os.environ.get("TORCHELASTIC_RESTART_COUNT", "0")),
                       int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1")),
                       socket.gethostname(), os.getpid())
    train = import_module("megatron.bridge.training.train")
    checkpointing = import_module("megatron.bridge.training.checkpointing")
    core = import_module("nvidia_resiliency_ext.checkpointing.async_ckpt.core")
    writer_type = checkpointing.FileSystemWriterAsync
    patches = []
    active = None
    preparing = waiting = False
    sequence = step_count = 0
    pending = {}
    node_observer = risk_history is not None and os.environ.get("LOCAL_RANK", "0") == "0"
    risk_fields = {}
    if risk_history is not None:
        from .risk_model import history_node, history_run_id

        risk_fields["risk_node"] = history_node(journal.host)
        risk_run = history_run_id(journal.run)
    exposure = None
    exposure_writer = None
    last_reported_step = None

    def report_exposure():
        nonlocal exposure_writer, last_reported_step
        if exposure is None or exposure[2] == last_reported_step:
            return
        if exposure_writer is None:
            write = partial(risk_history.record_progress, risk_run, journal.generation, risk_fields["risk_node"])
            exposure_writer = _ExposureWriter(write)
        exposure_writer.submit(exposure)
        last_reported_step = exposure[2]

    def install(owner, name, wrapper):
        original = getattr(owner, name)
        setattr(owner, name, wraps(original)(wrapper(original)))
        patches.append((owner, name, original))

    def track_step(original):
        signature = inspect.signature(original)

        def run(*args, **kwargs):
            nonlocal step_count, exposure
            state = signature.bind(*args, **kwargs).arguments["global_state"]
            step = state.train_state.step + 1
            wall_start = time.time_ns() if node_observer and exposure is None else None
            start = time.monotonic_ns()
            result = original(*args, **kwargs)
            end = time.monotonic_ns()
            if not result[3]:
                journal.record("step", step=step, start=start, end=end,
                               eligible=step_count > 0 and not result[1])
                step_count += 1
                if node_observer:
                    first = exposure[0] if exposure is not None else wall_start
                    exposure = (first, time.time_ns(), step)
                    if step_count == 1 or step % exposure_every_steps == 0:
                        report_exposure()
            return result
        return run

    def track_load(original):
        def load(manager, context):
            result = original(manager, context)
            if result[0] > 0 and not manager.checkpoint_config.finetune:
                journal.record("load", step=result[0], at=time.monotonic_ns())
            return result
        return load

    def track_save(original):
        signature = inspect.signature(original)

        def save(*args, **kwargs):
            nonlocal active, sequence
            if active is not None:
                return original(*args, **kwargs)
            call = signature.bind(*args, **kwargs).arguments
            step = call["state"].train_state.step
            sequence += 1
            active = _Save(step, f"{journal.run}:{journal.generation}:{step}:{sequence}",
                           not call.get("non_persistent_ckpt", False))
            frame = active
            journal.record("trigger", step=step, request=frame.request, persistent=frame.persistent,
                           at=time.monotonic_ns())
            start = time.monotonic_ns()
            ok = False
            try:
                result = original(*args, **kwargs)
                ok = True
                return result
            finally:
                end = time.monotonic_ns()
                active = None
                for event, fields in frame.events:
                    journal.record(event, request=frame.request, **fields)
                journal.record("foreground", request=frame.request, start=start, end=end, ok=ok)
                if ok:
                    cache, buffers, complete = _observed_buffers(frame.writer, writer_type._shm_tensor_cache)
                    if frame.request in pending:
                        pending[frame.request] = buffers
                    journal.record("memory", request=frame.request, shm=cache,
                                   at=time.monotonic_ns(), request_buffers=buffers,
                                   inflight=_union_storages(pending.values()), observed=complete,
                                   **_memory_budget(reserve))
        return save

    def track_prepare(original):
        def prepare(writer, *args, **kwargs):
            nonlocal preparing
            if active is None:
                return original(writer, *args, **kwargs)
            preparing = True
            active.writer = writer
            journal.record("stage_begin", request=active.request, at=time.monotonic_ns())
            start = time.monotonic_ns()
            try:
                return original(writer, *args, **kwargs)
            finally:
                preparing = False
                active.events.append(("stage", dict(start=start, end=time.monotonic_ns())))
        return prepare

    def track_done(original):
        def done(caller, blocking=False, no_dist=False):
            nonlocal waiting
            waiting = preparing and blocking and no_dist
            try:
                return original(caller, blocking=blocking, no_dist=no_dist)
            finally:
                waiting = False
        return done

    def track_wait(original):
        def sleep(seconds):
            if not waiting:
                return original(seconds)
            start = time.monotonic_ns()
            try:
                return original(seconds)
            finally:
                active.events.append(("blocked", dict(start=start, end=time.monotonic_ns())))
        return sleep

    def track_request(original):
        def schedule(queue, request):
            if active is not None:
                key, step, persistent = active.request, active.step, active.persistent
                directory = getattr(active.writer, "checkpoint_dir", None)

                def publishing():
                    journal.record("publish_begin", request=key, at=time.monotonic_ns())

                def committed():
                    at = time.monotonic_ns()
                    pending.pop(key, None)
                    journal.record("commit", request=key, step=step, durable=persistent, at=at)
                    if journal.rank == 0:
                        journal.record("stored", request=key, bytes=_checkpoint_size(directory))

                # Bracket the native callbacks, preserving their relative order.
                request.finalize_fns.insert(0, publishing)
                request.add_finalize_fn(committed)
            return original(queue, request)
        return schedule

    def track_submit(original):
        def schedule(caller, request):
            if active is None:
                return original(caller, request)
            writer, preload = request.async_fn, request.preload_fn
            key = active.request
            if writer is not None:
                request = request._replace(
                    async_fn=partial(_worker_call, journal, key, "write", writer),
                    preload_fn=partial(_worker_call, journal, key, "preload", preload) if preload else None,
                )
            journal.record("submit_begin", request=key, at=time.monotonic_ns(), writer=writer is not None,
                           call_index=request.call_idx)
            start = time.monotonic_ns()
            result = original(caller, request)
            pending[key] = {}
            active.events.append(("submit", dict(start=start, end=time.monotonic_ns(),
                                                writer=writer is not None, preload=preload is not None,
                                                call_index=request.call_idx)))
            return result
        return schedule

    def track_finalize(original):
        def finalize(queue, blocking=False, no_dist=False):
            outstanding = queue.get_num_unfinalized_calls()
            if not outstanding:
                return original(queue, blocking=blocking, no_dist=no_dist)
            start = time.monotonic_ns()
            completed = original(queue, blocking=blocking, no_dist=no_dist)
            record = dict(start=start, end=time.monotonic_ns(), outstanding=outstanding,
                          completed=completed, scope="save" if active else ("drain" if blocking else "poll"))
            if active is None:
                journal.record("finalize", **record)
            else:
                active.events.append(("finalize", record))
            return completed
        return finalize

    try:
        install(train, "train_step", track_step)
        install(train, "save_checkpoint_and_time", track_save)
        install(checkpointing, "save_checkpoint", track_save)
        install(checkpointing.DefaultCheckpointManager, "load", track_load)
        install(writer_type, "prepare_write_data", track_prepare)
        install(core, "sleep", track_wait)
        install(core.PersistentAsyncCaller, "is_current_async_call_done", track_done)
        install(core.PersistentAsyncCaller, "schedule_async_call", track_submit)
        install(core.AsyncCallsQueue, "schedule_async_request", track_request)
        install(core.AsyncCallsQueue, "maybe_finalize_async_calls", track_finalize)
        journal.record("started", schema=2, at=time.monotonic_ns(), **risk_fields)
        yield
    finally:
        for owner, name, original in reversed(patches):
            setattr(owner, name, original)
        report_exposure()
        if exposure_writer is not None:
            exposure_writer.close()


def _union_storages(records):
    result = {}
    for sizes in records:
        for storage, size in sizes.items():
            result[storage] = max(size, result.get(storage, 0))
    return result


def read_events(directory):
    """Read public raw measurements, ignoring a last partial line from a killed rank."""
    records = []
    for path in sorted(Path(directory).glob("*.jsonl")):
        with path.open(encoding="utf-8") as source:
            for line in source:
                if line.endswith("\n"):
                    records.append(json.loads(line))
    return sorted(records, key=lambda event: event["wall_ns"])


def previous_completed_step(directory, run, generation, world):
    """Recover the last completed step observed by every rank in a stopped attempt."""
    launch = sha256(run.encode()).hexdigest()[:16]
    ranks = {}
    for path in Path(directory).glob(f"{launch}.g{generation}.r*.trainer.jsonl"):
        with path.open(encoding="utf-8") as source:
            for line in source:
                if not line.endswith("\n"):
                    continue
                record = json.loads(line)
                if record["event"] == "step" and record["run"] == run and record["generation"] == generation:
                    rank, step = record["rank"], record["step"]
                    ranks[rank] = max(step, ranks.get(rank, 0))
    return min(ranks.values()) if ranks.keys() == set(range(world)) else None


def _duration(start, end):
    return (end - start) / 1e9


def _overlap(start, end, intervals):
    length = 0
    until = start
    for lo, hi in sorted(intervals):
        left, right = max(start, lo, until), min(end, hi)
        if right > left:
            length += right - left
            until = right
    return length / 1e9


def _request_values(events):
    submit, foreground = events.get("submit"), events.get("foreground")
    pre = events.get("preload_begin")
    write = events.get("write_end")
    bp = [(entry["start"], entry["end"]) for entry in events.get("blocked", ())]
    result = {}
    if not submit or not foreground or not foreground["ok"]:
        return result
    start, end = foreground["start"], foreground["end"]
    result["T_foreground"] = _duration(start, end)
    if submit["writer"]:
        worker_begin = pre if submit["preload"] else events.get("write_begin")
        if submit["preload"] and not worker_begin:
            return result
        if worker_begin:
            ready = worker_begin["at"]
            result["Q"] = _duration(submit["start"], ready)
            if submit["preload"]:
                bp.append((submit["start"], min(ready, submit["end"])))
        if write and write["ok"]:
            result["W"] = _duration(write["start"], write["end"])
    result["B"] = _overlap(start, end, bp)
    result["D"] = result["T_foreground"] - result["B"]
    return result


def _group_requests(records):
    requests = defaultdict(dict)
    for entry in records:
        if "request" in entry:
            group = requests[entry["request"]].setdefault(entry["rank"], {})
            kind = entry["event"]
            if kind in ("blocked", "finalize"):
                group.setdefault(kind, []).append(entry)
            else:
                group[kind] = entry
    return requests


def summarize(events, *, window=20):
    """Summarize the latest generation of one launch by rank, host and whole job."""
    if window <= 0:
        raise ValueError("window must be positive")
    if not events:
        return {"job": {}, "nodes": {}, "ranks": {}}
    if len({event["run"] for event in events}) != 1:
        raise ValueError("Profile directory must contain a single launch")
    generation = max(event["generation"] for event in events)
    records = [event for event in events if event["generation"] == generation]
    hosts = {event["rank"]: event["host"] for event in records}
    requests = _group_requests(records)
    steps, loads = defaultdict(dict), defaultdict(list)
    writers = defaultdict(list)
    for entry in records:
        kind, rank = entry["event"], entry["rank"]
        if kind == "step":
            steps[entry["step"]][rank] = entry
        elif kind == "load":
            loads[rank].append(entry["step"])
    for group in requests.values():
        for rank, request in group.items():
            if (write := request.get("write_end")) and write["ok"]:
                writers[hosts[rank]].append((write["start"], write["end"], True))
            elif begin := request.get("write_begin"):
                writers[hosts[rank]].append((begin["at"], float("inf"), False))
            elif (submit := request.get("submit")) and submit["writer"]:
                writers[hosts[rank]].append((submit["start"], float("inf"), False))
            elif (submit := request.get("submit_begin")) and submit["writer"]:
                writers[hosts[rank]].append((submit["at"], float("inf"), False))

    def scope(ranks):
        def metric(value=None, count=0, unit="seconds", at=None):
            return dict(value=value, valid=value is not None, samples=count, unit=unit,
                        updated_ns=at if value is not None else None)

        rank_set = set(ranks)
        values = {}
        clean, background = [], []
        for _, group in sorted(steps.items())[-window:]:
            if not rank_set <= group.keys() or not all(group[rank]["eligible"] for rank in ranks):
                continue
            samples = [group[rank] for rank in ranks]
            intervals = [(sample, interval) for sample in samples for interval in writers[sample["host"]]
                         if interval[0] < sample["end"] and sample["start"] < interval[1]]
            if any(not interval[2] for _, interval in intervals):
                continue
            durations = [_duration(sample["start"], sample["end"]) for sample in samples]
            sample_time = max(sample["wall_ns"] for sample in samples)
            (background if intervals else clean).append((max(durations), sample_time))
        tau = median(value for value, _ in clean) if clean else None
        values["tau"] = metric(tau, len(clean), at=clean[-1][1] if clean else None)
        values["I"] = metric(median(value for value, _ in background) - tau if background and clean else None,
                             len(background), at=min(clean[-1][1], background[-1][1]) if clean and background else None)

        timings = defaultdict(list)
        inputs = sorted(requests.values(), key=lambda group: max(
            event["wall_ns"] for request in group.values() for event in request.values()
            if isinstance(event, dict)))
        memories, commits = [], []
        expected = set(range(records[0]["world"]))
        for group in inputs:
            lead = group.get(0, {})
            if (commit := lead.get("commit")) and commit["durable"]:
                # Rank zero only reaches this observer after Bridge's global barrier.
                commits.append((commit["step"], commit["wall_ns"], lead.get("stored", {})))
            if not rank_set <= group.keys():
                continue
            if all("memory" in group[rank] for rank in ranks):
                memories.append({rank: group[rank]["memory"] for rank in ranks})
            timing = [_request_values(group[rank]) for rank in ranks]
            if all("D" in sample for sample in timing):
                critical = max(range(len(ranks)), key=lambda i: timing[i]["T_foreground"])
                at = group[ranks[critical]]["foreground"]["wall_ns"]
                for name in ("D", "B", "T_foreground"):
                    timings[name].append((timing[critical][name], at))
            for name in ("Q", "W"):
                needed = [index for index, rank in enumerate(ranks)
                          if group[rank].get("submit", {}).get("writer", True)]
                if needed and all(name in timing[index] for index in needed):
                    at = max(group[ranks[index]]["foreground"]["wall_ns"] for index in needed)
                    if name == "W":
                        at = max(group[ranks[index]]["write_end"]["wall_ns"] for index in needed)
                    timings[name].append((max(timing[index][name] for index in needed), at))

        for name in ("D", "Q", "W", "B", "T_foreground"):
            samples = timings[name][-window:]
            values[name] = metric(median(value for value, _ in samples) if samples else None,
                                  len(samples), at=samples[-1][1] if samples else None)
        current = max((step for step, group in steps.items() if rank_set <= group.keys()), default=None)
        progress_at = max((steps[current][rank]["wall_ns"] for rank in ranks), default=None) if current is not None else None
        common_loads = set.intersection(*(set(loads[rank]) for rank in expected)) if expected else set()
        durable = max([*common_loads, *(step for step, _, _ in commits)], default=None)
        if current is None:
            current = max(common_loads, default=None)
        durable_at = max((at for step, at, _ in commits if step == durable), default=None)
        if durable_at is None and durable is not None:
            durable_at = max((event["wall_ns"] for event in records
                              if event["event"] == "load" and event["step"] == durable), default=None)
        values["k_current"] = metric(current, int(current is not None), "steps", progress_at or durable_at)
        values["k_durable"] = metric(durable, int(durable is not None), "steps", durable_at)
        age = current - durable if current is not None and durable is not None and current >= durable else None
        values["A"] = metric(age, int(age is not None), "steps",
                             max(progress_at or 0, durable_at or 0))
        stored = next((sample for step, _, sample in reversed(commits) if step == durable), {})
        size = stored.get("bytes")
        values["S"] = metric(size, int(size is not None), "bytes", stored.get("wall_ns"))

        memory = memories[-1] if memories else {}
        memory_at = max((row["wall_ns"] for row in memory.values()), default=None)
        for name, key in (("M", "shm"), ("inflight", "inflight")):
            total = None
            if memory and all(row["observed"] for row in memory.values()):
                total = sum(sum(_union_storages(row[key] for rank, row in memory.items()
                                               if hosts[rank] == host).values())
                            for host in {hosts[rank] for rank in ranks})
            values[name] = metric(total, int(total is not None), "bytes", memory_at)
        budgets = [row.get("budget_bytes") for row in memory.values()]
        budget = min(budgets) if budgets and None not in budgets else None
        values["C"] = metric(budget, int(budget is not None), "bytes", memory_at)
        return values

    nodes = {host: scope(sorted(rank for rank, h in hosts.items() if h == host)) for host in set(hosts.values())}
    return {"generation": generation, "job": scope(list(range(records[0]["world"]))),
            "nodes": nodes, "ranks": {rank: scope([rank]) for rank in hosts}}
