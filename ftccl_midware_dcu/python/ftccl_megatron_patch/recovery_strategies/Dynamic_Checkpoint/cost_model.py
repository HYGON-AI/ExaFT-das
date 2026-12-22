# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Offline checkpoint timing, memory feasibility and Cicero interval search."""

from bisect import bisect_left
from collections import defaultdict, deque
from dataclasses import dataclass, field
from math import isfinite
from statistics import median
from typing import Mapping

from .profiler import _duration, _group_requests, _overlap, _request_values, _union_storages, summarize
from .risk_model import RiskEstimate


@dataclass(frozen=True)
class Timing:
    """All fields are seconds. Writer intervals are relative to foreground return."""

    tau: float
    delta_bg: float
    foreground: float
    reuse_gate: float
    submit_gate: float
    queue_wait: float
    writes: tuple[tuple[float, float], ...]
    publish: float
    poll: float


@dataclass(frozen=True)
class NodeMemory:
    """Storage IDs already deduplicated within a host and a checkpoint request."""

    budget_bytes: int | None
    allocated: Mapping[str, int]
    save_cache: Mapping[str, int]
    request_only: Mapping[str, int]
    updated_ns: int | None = None


@dataclass(frozen=True)
class PendingSave:
    """One outstanding request at the observation point (time zero)."""

    step: int
    writes: tuple[tuple[float, float], ...]
    shares_cache: bool
    durable: bool = True


@dataclass(frozen=True)
class Inputs:
    timing: Timing
    memory: Mapping[str, NodeMemory]
    current_step: int
    durable_step: int | None
    last_save_step: int
    pending: tuple[PendingSave, ...] = ()
    evidence: Mapping = field(default_factory=dict)


@dataclass(frozen=True)
class SavePrediction:
    step: int
    start: float
    end: float
    reuse_wait: float
    queue_wait: float
    write_ready: float


@dataclass(frozen=True)
class Candidate:
    f: int
    tau: float | None = None
    D_per_step: float | None = None
    B: float | None = None
    I: float | None = None
    A_bar: float | None = None
    R: float | None = None
    C_run: float | None = None
    J: float | None = None
    p_background: float | None = None
    memory: Mapping[str, int] = field(default_factory=dict)
    pending_peak: int | None = None
    current_step: int | None = None
    durable_step: int | None = None
    horizon_seconds: float | None = None
    saves: tuple[SavePrediction, ...] = ()
    commits: tuple[tuple[int, float], ...] = ()
    feasible: bool = False
    reason: tuple[str, ...] = ()


@dataclass(frozen=True)
class Solution:
    status: str
    f_optimal: int | None = None
    candidates: tuple[Candidate, ...] = ()
    reason: str | None = None
    inputs: Inputs | None = None
    risk: RiskEstimate | None = None
    lambda_per_second: float | None = None
    historical_scenario: bool = False


@dataclass
class _InFlight:
    step: int
    writes: tuple[tuple[float, float], ...]
    shares_cache: bool
    additional: bool = False
    durable: bool = True

    @property
    def ready(self):
        return max((end for _, end in self.writes), default=0.0)


def _missing(inputs):
    timing = inputs.timing
    if inputs.durable_step is None:
        return "No effective checkpoint has been observed."
    steps = (inputs.durable_step, inputs.last_save_step, inputs.current_step)
    if any(type(step) is not int or step < 0 for step in steps) or not steps[0] <= steps[1] <= steps[2]:
        return "Training, durable and last save steps must be ordered nonnegative integers."
    elapsed = (timing.foreground, timing.reuse_gate, timing.submit_gate, timing.queue_wait,
               timing.publish, timing.poll)
    if any(value is None or not isfinite(value) or value < 0 for value in elapsed):
        return "A measured foreground, queue or finalize duration is missing or invalid."
    if not timing.reuse_gate <= timing.submit_gate <= timing.foreground:
        return "The reuse and submission gates must lie within the foreground duration."
    tau, delta = timing.tau, timing.delta_bg
    if (tau is None or delta is None or not isfinite(tau) or not isfinite(delta)
            or tau <= 0 or not isfinite(tau + delta) or tau + delta <= 0):
        return "Both clean and background-overlap training step timing are required."
    if not inputs.memory or any(type(node.budget_bytes) is not int or node.budget_bytes < 0
                               for node in inputs.memory.values()):
        return "A valid safe budget is required for every allocated node."
    for node in inputs.memory.values():
        if any(type(size) is not int or size < 0 for sizes in
               (node.allocated, node.save_cache, node.request_only) for size in sizes.values()):
            return "Checkpoint memory observations must be nonnegative bytes."
        if node.save_cache.keys() & node.request_only.keys():
            return "Cache buffers and request-only storage must have disjoint identities."
    pending_steps = [save.step for save in inputs.pending]
    if pending_steps != sorted(pending_steps) or any(
        not 0 <= save.step <= inputs.current_step
        or (save.durable and not inputs.durable_step < save.step <= inputs.last_save_step)
        for save in inputs.pending
    ):
        return "Outstanding checkpoints have inconsistent progress."
    for intervals in (timing.writes, *(save.writes for save in inputs.pending)):
        if any(not isfinite(lo) or not isfinite(hi) or hi < lo for lo, hi in intervals):
            return "Writer intervals must be finite and ordered."
    return None


def _predict(inputs, rate, f, horizon_steps, limit):
    timing = inputs.timing
    pending = deque(_InFlight(save.step, save.writes, save.shares_cache, durable=save.durable)
                    for save in inputs.pending)
    current, durable = inputs.current_step, inputs.durable_step
    next_save = max(current + 1, inputs.last_save_step + f)
    t = area = lost_to_waiting = polling = 0.0
    overlapped = 0
    pending_peak = len(pending)
    saves, commits = [], []
    cached_delta = {
        node: sum(max(0, size - state.allocated.get(key, 0)) for key, size in state.save_cache.items())
        for node, state in inputs.memory.items()
    }
    transient = {node: sum(state.request_only.values()) for node, state in inputs.memory.items()}
    peak_bytes = dict.fromkeys(inputs.memory, 0)
    reuses = any(state.save_cache for state in inputs.memory.values())

    def advance(seconds):
        nonlocal t, area
        area += (current - durable) * seconds
        t += seconds

    def publish_ready(*, drain=False):
        nonlocal durable
        waiting = 0.0
        while pending and (drain or pending[0].ready <= t):
            request = pending.popleft()
            wait = max(0.0, request.ready - t)
            advance(wait)
            waiting += wait
            advance(timing.publish)
            if request.durable:
                durable = max(durable, request.step)
                commits.append((request.step, t))
        return waiting

    stop = current + horizon_steps
    while current < stop:
        if pending:
            advance(timing.poll)
            polling += timing.poll
            publish_ready()

        if pending:
            shortest = min(timing.tau, timing.tau + timing.delta_bg)
            overlaps = any(lo < hi and lo < t + shortest and t < hi
                           for request in pending for lo, hi in request.writes)
            overlapped += overlaps
            advance(timing.tau + (timing.delta_bg if overlaps else 0.0))
            current += 1
        else:
            clean = min(next_save, stop) - current
            advance(clean * timing.tau)
            area += timing.tau * clean * (clean - 1) / 2
            current += clean
        if current != next_save:
            continue

        start = t
        advance(timing.reuse_gate)
        reuse_wait = publish_ready(drain=True) if reuses and any(item.shares_cache for item in pending) else 0.0
        # New input buffers may be live during submission before the older request
        # is committed. Initial in-flight bytes are already covered by the budget.
        concurrent = 1 + sum(request.additional for request in pending)
        for node in peak_bytes:
            peak_bytes[node] = max(peak_bytes[node], cached_delta[node] + concurrent * transient[node])
        advance(timing.submit_gate - timing.reuse_gate)
        free_at = max((request.ready for request in pending), default=t)
        # NVRx CPU SHM waits for its persistent writer to accept preloading.
        submit_wait = max(0.0, free_at - t) + timing.queue_wait
        advance(submit_wait)
        advance(timing.foreground - timing.submit_gate)
        intervals = tuple((t + lo, t + hi) for lo, hi in timing.writes)
        pending.append(_InFlight(current, intervals, reuses, additional=True))
        request = pending[-1]
        saves.append(SavePrediction(current, start, t, reuse_wait, submit_wait,
                                    request.ready if intervals else t))
        pending_peak = max(pending_peak, len(pending))
        lost_to_waiting += reuse_wait + submit_wait
        next_save += f

    # The model uses a shared progress window for interference, waits and age.
    # The per-save foreground and successful publication costs are amortized by f.
    D_per_step = (timing.foreground + timing.publish) / f + polling / horizon_steps
    B = lost_to_waiting / horizon_steps
    p_background = overlapped / horizon_steps
    I = p_background * timing.delta_bg
    C_run = timing.tau + D_per_step + B + I
    A_bar = area / t
    reasons = tuple(f"{node}: needs {size} B of new buffers, budget {inputs.memory[node].budget_bytes} B"
                    for node, size in peak_bytes.items() if size > inputs.memory[node].budget_bytes)
    R = J = None
    if not all(isfinite(value) for value in (C_run, A_bar, t)):
        reasons += ("The forecast exceeded the supported numeric range.",)
    elif rate * max(f * C_run, A_bar * timing.tau) > limit:
        reasons += ("Fault exposure is outside the first-order rollback approximation.",)
    else:
        R = rate * C_run * A_bar * timing.tau
        J = C_run + R
    return Candidate(f, timing.tau, D_per_step, B, I, A_bar, R, C_run, J, p_background,
                     peak_bytes, pending_peak, current, durable, t, tuple(saves), tuple(commits),
                     not reasons, reasons)


def solve(inputs: Inputs, risk: RiskEstimate, f_min: int, f_max: int, *,
          horizon_steps: int, historical_scenario: bool = False,
          max_fault_exposure: float = 0.1) -> Solution:
    """Enumerate the requested range for the native CPU SHM and preload path.

    A comparable forecast must span at least the longest candidate interval.
    The first-order bound is on expected faults per save period or replay span.
    """
    common = dict(inputs=inputs, risk=risk, historical_scenario=historical_scenario)
    if (any(type(value) is not int for value in (f_min, f_max, horizon_steps))
            or not 0 < f_min <= f_max <= horizon_steps
            or not isfinite(max_fault_exposure) or not 0 < max_fault_exposure < 1):
        return Solution("invalid_config", reason="Use 0 < f_min <= f_max <= horizon_steps and a valid fault bound.",
                        **common)
    if not risk.valid:
        return Solution("insufficient_data", reason="No task-level risk estimate is available.", **common)
    if (risk.unit != "1/hour" or not isfinite(risk.rate) or risk.rate < 0
            or not (risk.scope == "task_rollback" or (historical_scenario and risk.scope == "task_event"))):
        return Solution("invalid_risk",
                        reason="Supply task rollback events/hour or enable the explicit task-event sensitivity scenario.",
                        **common)
    rate = risk.rate / 3600
    if reason := _missing(inputs):
        return Solution("insufficient_data", reason=reason, lambda_per_second=rate, **common)
    candidates = tuple(_predict(inputs, rate, f, horizon_steps, max_fault_exposure)
                       for f in range(f_min, f_max + 1))
    best = min((candidate for candidate in candidates if candidate.feasible),
               key=lambda candidate: (candidate.J, candidate.f), default=None)
    if best is None:
        return Solution("no_feasible_interval", candidates=candidates,
                        reason="Each candidate failed a feasibility or model-validity check.",
                        lambda_per_second=rate, **common)
    return Solution("ok", best.f, candidates, lambda_per_second=rate, **common)


def predict(inputs: Inputs, risk: RiskEstimate, f: int, *, horizon_steps: int,
            historical_scenario: bool = False) -> Candidate:
    """Evaluate one interval with the same checks as the interval search."""
    outcome = solve(inputs, risk, f, f, horizon_steps=horizon_steps, historical_scenario=historical_scenario)
    if outcome.candidates:
        return outcome.candidates[0]
    return Candidate(f, reason=(outcome.reason,))

class InsufficientProfile(ValueError):
    """The recorded events do not identify a required cost or memory input."""


def _generation(events):
    records = list(events)
    if not records or len({row["run"] for row in records}) != 1:
        raise InsufficientProfile("Supply events from one nonempty training launch.")
    generation = max(row["generation"] for row in records)
    return [row for row in records if row["generation"] == generation]


def _requests(records):
    groups = _group_requests(records)
    history = []
    for group in groups.values():
        triggers = [row["trigger"]["step"] for row in group.values() if "trigger" in row]
        if not triggers:
            continue
        if len(set(triggers)) != 1:
            raise InsufficientProfile("Ranks do not agree on the request step.")
        history.append((triggers[0], group))
    return sorted(history, key=lambda item: item[0])


def _persistent(group, *, legacy_trace=False):
    flags = {row[event][key] for row in group.values()
             for event, key in (("trigger", "persistent"), ("commit", "durable"))
             if key in row.get(event, {})}
    if len(flags) == 1:
        return flags.pop()
    if not flags and legacy_trace:
        return True
    raise InsufficientProfile("The request's persistent checkpoint type is unavailable or inconsistent.")


def _publishing(history, ranks, *, legacy_trace):
    spans = {rank: [] for rank in ranks}
    for _, group in history:
        if not all("commit" in group.get(rank, {}) for rank in ranks):
            continue
        if all("publish_begin" in group[rank] for rank in ranks):
            for rank in ranks:
                row = group[rank]
                spans[rank].append((row["publish_begin"]["at"], row["commit"]["at"]))
        elif legacy_trace:
            writes = [row["write_end"]["end"] for row in group.values()
                      if row.get("write_end", {}).get("ok")]
            if not writes:
                continue
            ready = max(writes)
            for rank in ranks:
                end = group[rank]["commit"]["at"]
                waits = [event["end"] for _, future in history
                         for event in future.get(rank, {}).get("blocked", ())
                         if ready < event["end"] <= end]
                start = max(ready, *waits) if waits else ready
                if start <= end:
                    spans[rank].append((start, end))
    if not all(spans.values()):
        raise InsufficientProfile("Missing timing between native finalize entry and global commit.")
    return spans


def _poll_seconds(records, ranks, history, publishing, *, window, legacy_trace):
    training = {rank: sorted((row for row in records if row["rank"] == rank and row["event"] == "step"),
                             key=lambda row: row["step"]) for rank in ranks}
    polls = defaultdict(dict)
    for rank in ranks:
        steps = training[rank]
        if not legacy_trace:
            starts = [row["start"] for row in steps]
            for row in records:
                if row["rank"] != rank or row["event"] != "finalize" or row["scope"] != "poll":
                    continue
                index = bisect_left(starts, row["end"])
                if index < len(steps):
                    spent = _duration(row["start"], row["end"])
                    spent -= _overlap(row["start"], row["end"], publishing[rank])
                    step = steps[index]["step"]
                    polls[step][rank] = polls[step].get(rank, 0.0) + max(0.0, spent)
        else:
            for previous, current in zip(steps, steps[1:]):
                prior = [request[rank] for _, request in history if rank in request
                         and 0 <= request[rank].get("foreground", {}).get("end", -1) <= current["start"]]
                outstanding = any(row.get("commit", {}).get("at", float("inf")) > current["start"]
                                  for row in prior)
                if outstanding:
                    boundary = max([previous["end"], *(row["foreground"]["end"] for row in prior)])
                    polls[current["step"]][rank] = _duration(boundary, current["start"])
    aligned = [max(group.values()) for _, group in sorted(polls.items()) if ranks <= group.keys()][-window:]
    if not aligned:
        raise InsufficientProfile("No aligned training-loop finalize poll timing is available.")
    return median(aligned), len(aligned)


def _submit_wait(row, older):
    submit = row["submit"]
    if not submit["writer"] or not submit["preload"]:
        return 0.0
    ready = min(row["preload_begin"]["at"], submit["end"])
    occupied = [(previous.get("preload_begin", {}).get("at", previous["write_end"]["start"]),
                 previous["write_end"]["end"])
                for previous in older if previous.get("write_end", {}).get("ok")]
    already_counted = occupied + [(entry["start"], entry["end"]) for entry in row.get("blocked", ())]
    start = max(submit["start"], row["foreground"]["start"])
    end = min(ready, row["foreground"]["end"])
    return max(0.0, _duration(start, end) - _overlap(start, end, already_counted))


def _fit(records, ranks, *, window, legacy_trace):
    profile = summarize(records, window=window)["job"]
    if not all(profile[name]["valid"] for name in ("tau", "I")):
        raise InsufficientProfile("Clean and background-overlap Step samples are both required.")
    history = _requests(records)
    complete = [(step, group) for step, group in history if all(
        "D" in _request_values(group.get(rank, {})) and "stage" in group.get(rank, {})
        and "commit" in group.get(rank, {}) for rank in ranks
    )]
    persistent = [(step, group) for step, group in complete if _persistent(group)][-window:]
    if not persistent:
        raise InsufficientProfile("No complete timed save request across the allocated ranks.")
    sample_step, sample = persistent[-1]
    measured_schema = all("publish_begin" in sample[rank] for rank in ranks)
    approximate = legacy_trace and not measured_schema
    if approximate and len({row["host"] for row in records}) != 1:
        raise InsufficientProfile("Legacy commit-tail inference requires one shared host clock.")
    publishing = _publishing(complete, ranks, legacy_trace=approximate)
    poll, poll_samples = _poll_seconds(records, ranks, complete, publishing,
                                       window=window, legacy_trace=approximate)
    critical = max(sorted(ranks), key=lambda rank: _request_values(sample[rank])["T_foreground"])
    row = sample[critical]
    foreground, submit = row["foreground"], row["submit"]
    start, end = foreground["start"], foreground["end"]
    blocked = [(entry["start"], entry["end"]) for entry in row.get("blocked", ())]
    wait_spans = blocked.copy()
    if submit["writer"] and submit["preload"]:
        wait_spans.append((submit["start"], min(row["preload_begin"]["at"], submit["end"])))
    excluded = wait_spans + publishing[critical]

    def own_time(until):
        return max(0.0, _duration(start, until) - _overlap(start, until, excluded))

    reuse_point = min((entry["start"] for entry in row.get("finalize", ())),
                      default=min((lo for lo, _ in blocked), default=row["stage"]["start"]))
    reuse_gate = own_time(max(start, min(reuse_point, submit["start"])))
    queue_wait = _submit_wait(row, (group.get(critical, {}) for step, group in history if step < sample_step))
    writes, seconds = [], {}
    for rank in sorted(ranks):
        lane = sample[rank]
        if not lane["submit"]["writer"]:
            continue
        write = lane.get("write_end")
        if not lane["submit"]["preload"] or not write or not write["ok"]:
            raise InsufficientProfile("Each writer needs an observed CPU SHM preload and successful write.")
        origin = lane["foreground"]["end"]
        writes.append((_duration(origin, write["start"]), _duration(origin, write["end"])))
        seconds[rank] = _duration(write["start"], write["end"])
    if not writes:
        raise InsufficientProfile("No background writer interval was observed.")
    published = {rank: {group[rank]["commit"]["at"] for _, group in persistent} for rank in ranks}
    durations = [[_duration(lo, hi) for lo, hi in publishing[rank] if hi in published[rank]] for rank in ranks]
    if not all(durations):
        raise InsufficientProfile("Missing finalize timing for a persistent checkpoint.")
    publish = max(median(samples) for samples in durations)
    timing = Timing(profile["tau"]["value"], profile["I"]["value"], own_time(end),
                    reuse_gate, own_time(submit["start"]), queue_wait, tuple(writes), publish, poll)
    evidence = {
        "calibration_run": records[0]["run"], "calibration_generation": records[0]["generation"],
        "save_step": sample_step, "critical_rank": critical, "clean_step": profile["tau"],
        "background_step_delta": profile["I"], "poll_samples": poll_samples,
        "finalize_timing": "legacy_trace_estimate" if approximate else "measured",
        "observed_foreground_seconds": _request_values(row),
        "write_seconds_by_rank": seconds, "stored_checkpoint_bytes": profile["S"],
        "writer_preload_seconds_by_rank": {
            rank: _duration(lane["preload_end"]["start"], lane["preload_end"]["end"])
            for rank, lane in sample.items() if lane.get("preload_end", {}).get("ok")
        },
    }
    return timing, evidence


def _request_buffers(history, rank, row):
    memory = row["memory"]
    buffers = memory.get("request_buffers")
    if buffers is not None:
        return buffers
    anchor = memory.get("at", row["foreground"]["end"])
    in_progress = sum(group[rank].get("submit", {}).get("start", float("inf")) <= anchor
                      < group[rank].get("commit", {}).get("at", float("inf"))
                      for _, group in history if rank in group)
    buffers = memory["inflight"]
    if in_progress != 1 or (memory["shm"] and row["submit"]["writer"] and
                            not memory["shm"].keys() & buffers.keys()):
        raise InsufficientProfile(f"Rank {rank}: legacy in-flight bytes cannot identify this request.")
    return buffers


def _node_memory(history, hosts, template_history, *, legacy_trace, window):
    if not history:
        raise InsufficientProfile("No checkpoint memory snapshot was observed.")
    _, latest = history[-1]
    templates = [(step, group) for step, group in template_history
                 if all(group.get(rank, {}).get("memory", {}).get("observed") for rank in hosts)
                 and _persistent(group, legacy_trace=legacy_trace)][-window:]
    if not templates:
        raise InsufficientProfile("A persistent checkpoint buffer layout has not been observed.")
    ranks_by_host = defaultdict(list)
    for rank, host in hosts.items():
        ranks_by_host[host].append(rank)
    result = {}
    for host, ranks in ranks_by_host.items():
        caches, budgets, requested_cache, request_only = [], [], [], []
        for rank in ranks:
            row = latest.get(rank, {})
            memory = row.get("memory")
            if not memory or not memory["observed"] or memory.get("budget_bytes") is None:
                raise InsufficientProfile(f"{host}: missing a valid node memory or budget snapshot.")
            caches.append(memory["shm"])
            budgets.append((memory["budget_bytes"], memory["wall_ns"]))
            layouts = []
            for _, group in templates:
                sample = group[rank]
                buffers = _request_buffers(template_history, rank, sample)
                layout = {key: size for key, size in buffers.items() if key in sample["memory"]["shm"]}
                layouts.append(layout)
            if any(layout != layouts[-1] for layout in layouts[:-1]):
                raise InsufficientProfile(f"{host}: observed persistent SHM layout changed.")
            requested_cache.append(layouts[-1])
            request_only.append({key: size for key, size in buffers.items() if key not in layouts[-1]})
        allocated = _union_storages(caches)
        budget, updated = min(budgets)
        result[host] = NodeMemory(budget, allocated, _union_storages(requested_cache),
                                  _union_storages(request_only), updated)
    return result


def _in_flight(records, history, hosts, memory, durable, write_seconds, *, legacy_trace):
    # Monotonic clocks are only compared within the same training rank.
    def anchor(rank):
        return max((row.get("end", row.get("at", 0)) for row in records
                    if row["rank"] == rank and row["event"] in
                    ("step", "foreground", "memory", "commit", "preload_end", "write_end", "write_begin")),
                   default=0)

    anchors = {rank: anchor(rank) for rank in hosts}
    pending = []
    for step, group in history:
        if all("commit" in group.get(rank, {}) for rank in hosts):
            continue
        persistent = _persistent(group, legacy_trace=legacy_trace)
        if persistent and step <= durable:
            continue
        intervals = []
        shares_cache = False
        for rank, host in hosts.items():
            row = group.get(rank, {})
            if not row.get("foreground", {}).get("ok") or "submit" not in row:
                raise InsufficientProfile("The latest save has not reached the native foreground return.")
            if "write_end" in row and not row["write_end"]["ok"]:
                raise InsufficientProfile("An outstanding checkpoint write failed.")
            if not row.get("memory", {}).get("observed"):
                raise InsufficientProfile("Outstanding checkpoint buffer identities are unavailable.")
            shares_cache |= bool(_request_buffers(history, rank, row).keys() & memory[host].save_cache.keys())
            if not row["submit"]["writer"] or row.get("write_end", {}).get("ok"):
                continue
            began = row.get("write_begin", {}).get("at")
            if began is None or rank not in write_seconds:
                raise InsufficientProfile("The outstanding writer has no usable service-time observation.")
            lo = _duration(anchors[rank], began)
            hi = lo + write_seconds[rank]
            if hi <= 0:
                raise InsufficientProfile("The outstanding write exceeds the observed service time.")
            intervals.append((lo, hi))
        pending.append(PendingSave(step, tuple(intervals), shares_cache, durable=persistent))
    return tuple(pending)


def inputs_from_profile(events, *, calibration_events=None, window=20, legacy_trace=False) -> Inputs:
    """Combine a trainer snapshot with measured timing from the same save layout.

    Pass a separate calibration trace for a holdout replay. Legacy timing
    inference is opt-in and uses only single-host recorded time intervals.
    """
    records = _generation(events)
    calibration = records if calibration_events is None else _generation(calibration_events)
    ranks = set(range(records[0]["world"]))
    hosts = {row["rank"]: row["host"] for row in records}
    fit_hosts = {row["rank"]: row["host"] for row in calibration}

    def layout(placement):
        return {frozenset(rank for rank in placement if placement[rank] == host) for host in placement.values()}

    if (ranks != hosts.keys() or layout(fit_hosts) != layout(hosts)
            or any(row["world"] != len(ranks) for row in records + calibration)):
        raise InsufficientProfile("The same complete rank layout is required for both traces.")
    progress = summarize(records, window=window)["job"]
    current, durable = (progress[key]["value"] for key in ("k_current", "k_durable"))
    if current is None or durable is None:
        raise InsufficientProfile("Current and recoverable checkpoint steps have not been observed.")
    history = _requests(records)
    timing, evidence = _fit(calibration, ranks, window=window, legacy_trace=legacy_trace)
    persistent_steps = [step for step, group in history if _persistent(group, legacy_trace=legacy_trace)]
    # Only buffers in the same generation share meaningful storage identities.
    templates = history
    if (not persistent_steps and (records[0]["run"], records[0]["generation"]) ==
            (calibration[0]["run"], calibration[0]["generation"])):
        templates = _requests(calibration)
    memory = _node_memory(history, hosts, templates, legacy_trace=legacy_trace, window=window)
    pending = _in_flight(records, history, hosts, memory, durable, evidence["write_seconds_by_rank"],
                         legacy_trace=legacy_trace)
    last_save = max([durable, *persistent_steps])
    evidence.update(snapshot_run=records[0]["run"], snapshot_generation=records[0]["generation"],
                    horizon="common completed steps, excluding terminal drain")
    return Inputs(timing, memory, current, durable, last_save, pending, evidence)


def solve_profile(events, risk: RiskEstimate, f_min: int, f_max: int, *,
                  horizon_steps: int, window: int = 20, historical_scenario: bool = False) -> Solution:
    """Solve directly from a Profiler recording, requiring measured finalize timing."""
    try:
        inputs = inputs_from_profile(events, window=window)
    except InsufficientProfile as error:
        return Solution("insufficient_data", reason=str(error), risk=risk, historical_scenario=historical_scenario)
    return solve(inputs, risk, f_min, f_max, horizon_steps=horizon_steps, historical_scenario=historical_scenario)
