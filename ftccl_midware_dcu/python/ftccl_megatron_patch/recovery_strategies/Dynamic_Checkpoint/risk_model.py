# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Historical fault event rates and independent-node checkpoint rollback risk."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from itertools import combinations
import json
import logging
from math import exp, fsum, isfinite, log
import os
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
import time
from typing import TYPE_CHECKING, Iterable, Mapping
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

if TYPE_CHECKING:
    from .cluster_manager_adapter import ClusterManagerView

_LOG = logging.getLogger(__name__)
_HEALTH_FEATURES = ("score", "nhc_abnormal")
_HARDWARE_FEATURES = ("hcu_vram", "cpu_memory", "swap")
_TELEMETRY_FEATURES = ("nhc_abnormal", *_HARDWARE_FEATURES)


@dataclass(frozen=True)
class RiskEstimate:
    rate: float | None
    scope: str
    source: str
    conditions: str
    events: int | None = None
    exposure_hours: float | None = None
    unit: str = "1/hour"

    @property
    def valid(self):
        return self.rate is not None


def _rate(value):
    if not isfinite(value) or value < 0:
        raise ValueError("A fault rate must be finite and nonnegative.")
    return float(value)


def explicit_task_rate(rate_per_hour: float, *, scope: str) -> RiskEstimate:
    if scope not in {"task_event", "task_rollback"}:
        raise ValueError("Specify whether the task rate counts events or rollbacks.")
    return RiskEstimate(_rate(rate_per_hour), scope, "explicit", "Caller-supplied rate.")


def historical_task_rate(fault_count: int, hours: float, *, source: str) -> RiskEstimate:
    if type(fault_count) is not int or fault_count < 0 or not isfinite(hours) or hours <= 0:
        raise ValueError("A historical rate needs nonnegative integer counts and positive exposure hours.")
    return RiskEstimate(
        _rate(fault_count / hours), "task_event", source,
        "Observed task wall time. The number of rollback events is unavailable.", fault_count, hours,
    )


@dataclass(frozen=True)
class NodeExposure:
    node: str
    start: datetime
    end: datetime
    observed_at: datetime
    attempt_id: tuple[str, int] | None = None


@dataclass(frozen=True)
class NodeIncident:
    incident_id: str
    node: str
    occurred_at: datetime
    observed_at: datetime
    label_observed_at: datetime | None
    independent_node_fault: bool | None
    rolled_back: bool | None
    attempt_id: tuple[str, int] | None = None


def _utc(value):
    if value.utcoffset() is None:
        raise ValueError("Supply a timezone-aware timestamp.")
    return value.astimezone(timezone.utc)


def pooled_node_base_rate(
    exposures: Iterable[NodeExposure],
    incidents: Iterable[NodeIncident],
    *,
    as_of: datetime,
    source: str,
    coverage_confirmed: bool = False,
) -> RiskEstimate:
    """Pool independent rollback counts over confirmed active node-hours.

    Inputs must cover normal training as well as fault periods. Incident IDs
    identify a reconciled root cause across all alarm sources within a job.
    """
    cutoff = _utc(as_of)
    scope = "node_rollback"
    if not coverage_confirmed:
        return RiskEstimate(None, scope, source, "Training exposure or rollback label coverage is unverified.")
    windows = defaultdict(list)
    for exposure in exposures:
        start, end, observed = map(_utc, (exposure.start, exposure.end, exposure.observed_at))
        if not exposure.node or not start < end <= observed:
            raise ValueError("A node interval must be complete when it is observed.")
        if observed <= cutoff:
            windows[exposure.node].append((start, end))

    for node, intervals in windows.items():
        union = []
        for start, end in sorted(intervals):
            if union and start <= union[-1][1]:
                start, previous_end = union.pop()
                end = max(end, previous_end)
            union.append((start, end))
        windows[node] = union
    hours = fsum((end - start).total_seconds() / 3600 for intervals in windows.values()
                 for start, end in intervals)
    if not hours:
        return RiskEstimate(None, scope, source, "No observed training exposure before the cutoff.")

    labels, unknown = {}, set()
    for incident in incidents:
        occurred, observed = map(_utc, (incident.occurred_at, incident.observed_at))
        if not incident.incident_id or not incident.node or observed < occurred:
            raise ValueError("An incident needs a stable ID, node and causal observation time.")
        if observed > cutoff or not any(start <= occurred < end
                                        for start, end in windows.get(incident.node, ())):
            continue
        label_at = None if incident.label_observed_at is None else _utc(incident.label_observed_at)
        if label_at is not None and label_at < observed:
            raise ValueError("The incident label must be observed after the incident.")
        key = incident.incident_id
        independent = incident.independent_node_fault
        if label_at is None or label_at > cutoff or independent is None or (independent and incident.rolled_back is None):
            unknown.add(key)
            continue
        label = (incident.node, occurred, incident.rolled_back) if independent else None
        if key in labels and labels[key] != label:
            return RiskEstimate(None, scope, source, "Conflicting root-cause labels for one incident.", exposure_hours=hours)
        labels[key] = label
    if unknown - labels.keys():
        return RiskEstimate(None, scope, source, "Some incidents lack an as-of rollback label.", exposure_hours=hours)
    count = sum(label is not None and label[2] is True for label in labels.values())
    return RiskEstimate(count / hours, scope, source, "Confirmed independent rollback events per active node-hour.",
                        count, hours)


@dataclass(frozen=True)
class NodeCalibration:
    base_per_hour: float
    score_beta: float | None
    feature_betas: Mapping[str, float]
    fit_end: datetime
    available_at: datetime
    source: str
    events: int | None = None
    exposure_hours: float | None = None


def adjusted_node_rate(
    calibration: NodeCalibration | None,
    *,
    normalized_score: float | None,
    features: Mapping[str, float],
    score_at: datetime,
    features_at: datetime,
    as_of: datetime,
) -> RiskEstimate:
    scope = "node_rollback"
    if calibration is None:
        return RiskEstimate(None, scope, "calibration", "Historical coefficients are unavailable.")
    fit_end, available, cutoff = map(_utc, (calibration.fit_end, calibration.available_at, as_of))
    if not fit_end <= available <= cutoff or max(_utc(score_at), _utc(features_at)) > cutoff:
        return RiskEstimate(None, scope, calibration.source, "Calibration or inputs were unavailable at the cutoff.")
    if calibration.score_beta is not None and (normalized_score is None or not 0 <= normalized_score <= 1):
        return RiskEstimate(None, scope, calibration.source, "Normalized Cluster Manager score is unavailable.")
    if any(key not in features or not isfinite(features[key]) for key in calibration.feature_betas):
        return RiskEstimate(None, scope, calibration.source, "Required hardware features are unavailable.")
    terms = [beta * features[name] for name, beta in calibration.feature_betas.items()]
    if calibration.score_beta is not None:
        terms.append(calibration.score_beta * normalized_score)
    if not all(isfinite(term) for term in terms):
        raise ValueError("Coefficient products must be finite.")
    base = _rate(calibration.base_per_hour)
    try:
        rate = exp(log(base) + fsum(terms)) if base else 0.0
    except OverflowError:
        return RiskEstimate(None, scope, calibration.source, "Adjusted rate exceeds the numeric range.")
    return RiskEstimate(rate, scope, calibration.source, "Independent node rate using caller-supplied calibration.")


def aggregate_task_rate(
    nodes: Mapping[str, RiskEstimate], *, shared_rollback_per_hour: float | None = None
) -> RiskEstimate:
    if not nodes or any(not value.valid or value.scope != "node_rollback" for value in nodes.values()):
        return RiskEstimate(None, "task_rollback", "node_aggregation", "Independent node rates are unavailable.")
    independent = fsum(value.rate for value in nodes.values())
    if shared_rollback_per_hour is None:
        return RiskEstimate(independent, "task_independent_node_rollback", "node_aggregation",
                            "Independent contribution. The shared component is unavailable.")
    return RiskEstimate(independent + _rate(shared_rollback_per_hour), "task_rollback", "node_aggregation",
                        "Caller supplied a disjoint, task-level shared rollback rate.")


@dataclass(frozen=True)
class ClusterRiskConfig:
    """Optional task-risk enhancement backed by local files."""

    history_dir: str
    score_scale: float
    min_node_hours: float
    blacklist_path: str | None = None
    node_snapshots_path: str | None = None
    incident_labels_path: str | None = None
    naive_timezone: str | None = None
    decay_half_life_hours: float | None = None
    shared_rollback_per_hour: float | None = None
    coverage_confirmed: bool = False
    min_calibration_events: int = 3
    experiment: bool = False
    experimental_score_beta: float | None = None
    hw_summary_path: str | None = None
    hw_detail_dir: str | None = None
    node_status_path: str | None = None
    max_hardware_age_seconds: float = 600
    max_health_age_seconds: float = 360
    risk_mode: str = "auto"

    @property
    def uses_telemetry(self):
        return bool(self.risk_mode != "auto" or self.hw_summary_path or self.hw_detail_dir or self.node_status_path)

    def __post_init__(self):
        if not isinstance(self.history_dir, str) or not self.history_dir:
            raise ValueError("Configure a persistent history_dir for Cluster Manager risk")
        names = ["score_scale", "min_node_hours", "max_hardware_age_seconds", "max_health_age_seconds"]
        if self.decay_half_life_hours is not None:
            names.append("decay_half_life_hours")
        for name in names:
            value = getattr(self, name)
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite positive number")
        if type(self.coverage_confirmed) is not bool or type(self.experiment) is not bool:
            raise ValueError("coverage_confirmed and experiment must be Boolean")
        if type(self.min_calibration_events) is not int or self.min_calibration_events < 2:
            raise ValueError("min_calibration_events must be at least two")
        if self.naive_timezone is not None:
            if not isinstance(self.naive_timezone, str):
                raise ValueError("naive_timezone must be an IANA timezone name")
            try:
                ZoneInfo(self.naive_timezone)
            except ZoneInfoNotFoundError as error:
                raise ValueError("Unknown Cluster Manager timezone") from error
        if self.shared_rollback_per_hour is not None:
            if type(self.shared_rollback_per_hour) not in (int, float):
                raise ValueError("shared_rollback_per_hour must be numeric")
            _rate(self.shared_rollback_per_hour)
        if self.experimental_score_beta is not None and (
            not self.experiment or type(self.experimental_score_beta) not in (int, float)
            or not isfinite(self.experimental_score_beta)
        ):
            raise ValueError("Configure a finite experimental_score_beta only in an experiment")
        if self.risk_mode not in ("auto", "A", "B", "C", "D"):
            raise ValueError("risk_mode must be auto, A, B, C, or D")

    @classmethod
    def read(cls, data, base: Path):
        if not isinstance(data, dict):
            raise ValueError("cluster_manager must be a configuration object")
        values = data.copy()
        work_dir = values.pop("work_dir", None)
        work = base / work_dir if work_dir is not None else None
        env_blacklist = os.environ.get("BLACKLIST_PERSISTENCE_PATH")
        if "blacklist_path" not in values and (env_blacklist or work is not None):
            values["blacklist_path"] = str((work or base) / (env_blacklist or "blacklist.json"))
        workspace_files = {"node_snapshots_path": "node_snapshots.json", "hw_summary_path": "hw_summary.json",
                           "hw_detail_dir": "hw_detail", "node_status_path": "node_status.json"}
        if work is not None:
            for name, filename in workspace_files.items():
                values.setdefault(name, str(work / "workspace" / filename))
        for name in ("history_dir", "blacklist_path", "incident_labels_path", *workspace_files):
            value = values.get(name)
            if value is not None:
                if not isinstance(value, str) or not value:
                    raise ValueError(f"{name} must be a file path")
                values[name] = str(Path(os.path.abspath(base / value)))
        return cls(**values)


@dataclass(frozen=True)
class ScoredExposure:
    interval: NodeExposure
    score_at: datetime
    normalized_score: float | None
    features: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class RiskHistorySnapshot:
    exposures: tuple[NodeExposure, ...] = ()
    incidents: tuple[NodeIncident, ...] = ()
    scored: tuple[ScoredExposure, ...] = ()
    unknown_incidents: tuple[str, ...] = ()


def _wall_time(nanos):
    if type(nanos) is not int or nanos <= 0:
        raise ValueError("Expected a positive Unix timestamp in nanoseconds")
    return datetime.fromtimestamp(nanos / 1_000_000_000, timezone.utc)


def history_run_id(rendezvous_id):
    launch = os.environ.get("FTCCL_DYNAMIC_RISK_RUN_ID")
    if not launch and (job := os.environ.get("SLURM_JOB_ID")):
        launch = f"slurm:{job}:{os.environ.get('SLURM_STEP_ID', '')}"
    profile = os.environ.get("FTCCL_DYNAMIC_PROFILE_DIR")
    return json.dumps((rendezvous_id, launch, os.path.abspath(profile) if profile else None),
                      separators=(",", ":"))


def history_node(host):
    return os.environ.get("SLURMD_NODENAME") or host


class RiskHistory:
    """Keep node progress and observed failures outside every checkpoint lineage."""

    def __init__(self, config: ClusterRiskConfig):
        self.config = config
        self.root = Path(config.history_dir) / ("experiment" if config.experiment else "production")
        self._cache = {}
        self._last_scores = {}

    @staticmethod
    def _tag(value: str) -> str:
        return sha256(value.encode()).hexdigest()[:16]

    @classmethod
    def incident_id(cls, run: str, generation: int) -> str:
        return f"{cls._tag(run)}:{generation}"

    def _write(self, kind, run, generation, suffix="", **fields):
        from .recovery import write_record

        directory = self.root / self._tag(run)
        directory.mkdir(parents=True, exist_ok=True)
        write_record(directory / f"{kind}.g{generation}{suffix}.json",
                     dict(run=run, generation=generation, experiment=self.config.experiment, **fields))

    def record_progress(self, run, generation, node, started_ns, completed_ns, step):
        self._write("progress", run, generation, f".{self._tag(node)}", node=node, started_ns=started_ns,
                    completed_ns=completed_ns, step=step)

    def record_failure(self, run, generation, node, observed_ns, *, receipt=None):
        self._write("failure", run, generation, f".{self._tag(node)}", node=node, observed_ns=observed_ns,
                    receipt=receipt)

    def record_restore(self, run, generation, *, loaded_step, previous_step, observed_ns):
        self._write("restore", run, generation, loaded_step=loaded_step, previous_step=previous_step,
                    observed_ns=observed_ns)

    def record_scores(self, run, generation, observed_ns, scores, *, telemetry=None):
        key = (run, generation)
        observations = (dict(scores), telemetry or {})
        if self._last_scores.get(key) == observations:
            return
        directory = self.root / self._tag(run)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / f"scores.g{generation}.jsonl").open("a", encoding="utf-8") as stream:
            row = dict(run=run, generation=generation, experiment=self.config.experiment,
                       observed_ns=observed_ns, score_scale=self.config.score_scale,
                       decay_half_life_hours=self.config.decay_half_life_hours, scores=scores)
            if telemetry:
                row["telemetry"] = telemetry
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        self._last_scores[key] = observations

    def _read(self, path, *, lines=False):
        stat = path.stat()
        stamp = (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
        previous = self._cache.get(path)
        if previous is not None and previous[0] == stamp:
            return previous[1]
        with path.open(encoding="utf-8") as stream:
            value = [json.loads(line) for line in stream if line.endswith("\n")] if lines else json.load(stream)
        self._cache[path] = (stamp, value)
        return value

    def _records(self, kind):
        lines = kind == "scores"
        pattern = f"*/{kind}.g*.json" + ("l" if lines else "")
        for path in self.root.glob(pattern):
            try:
                items = self._read(path, lines=lines)
            except FileNotFoundError:
                continue
            for item in (items if lines else (items,)):
                if item["experiment"] is self.config.experiment:
                    yield item

    def _labels(self):
        if self.config.incident_labels_path is None:
            return {}
        try:
            data = self._read(Path(self.config.incident_labels_path))
        except FileNotFoundError:
            return {}
        if data["version"] != 1 or not isinstance(data["labels"], list) or type(data.get("experiment")) is not bool:
            raise ValueError("Unknown risk incident label format")
        if data["experiment"] != self.config.experiment:
            return {}
        labels = {}
        for row in data["labels"]:
            incident_id, node = row["incident_id"], row["node"]
            independent, source = row["independent_node_fault"], row["source"]
            if (not isinstance(incident_id, str) or not incident_id or type(independent) is not bool
                    or not isinstance(source, str) or not source
                    or (independent and (not isinstance(node, str) or not node))):
                raise ValueError("Invalid root-cause label")
            occurred = _utc(datetime.fromisoformat(row["occurred_at"]))
            observed = _utc(datetime.fromisoformat(row["observed_at"]))
            item = (node, independent, occurred, observed, source)
            if labels.setdefault(incident_id, item) != item:
                raise ValueError("Conflicting root-cause labels")
        return labels

    def read(self, *, as_of):
        cutoff = _utc(as_of)
        spans, failures = {}, defaultdict(list)
        for row in self._records("progress"):
            start, end = _wall_time(row["started_ns"]), _wall_time(row["completed_ns"])
            if start < end <= cutoff:
                attempt = (row["run"], row["generation"])
                spans[(*attempt, row["node"])] = NodeExposure(row["node"], start, end, end, attempt)
        for row in self._records("failure"):
            if _wall_time(row["observed_ns"]) <= cutoff:
                failures[(row["run"], row["generation"])].append(row)
        restored = {(row["run"], row["generation"]): row for row in self._records("restore")
                    if _wall_time(row["observed_ns"]) <= cutoff}
        labels = self._labels()
        incidents, unknown = [], []
        for identity, reports in failures.items():
            incident_id = self.incident_id(*identity)
            restore = restored.get(identity)
            previous = restore.get("previous_step") if restore is not None else None
            if previous is not None and previous == restore["loaded_step"]:
                continue
            label = labels.get(incident_id)
            if label is None:
                unknown.append(incident_id)
                continue
            node, independent, occurred_at, classified_at, _ = label
            if classified_at > cutoff:
                unknown.append(incident_id)
                continue
            # A survivor may report the first worker exit. The verified
            # incident label and the active layout determine the root node.
            observed_at = _wall_time(min(row["observed_ns"] for row in reports))
            if not occurred_at <= observed_at <= classified_at:
                unknown.append(incident_id)
                continue
            if not independent:
                continue
            if previous is None or previous < restore["loaded_step"]:
                unknown.append(incident_id)
                continue
            key = (*identity, node)
            window = spans.get(key)
            if window is None or occurred_at < window.start:
                unknown.append(incident_id)
                continue
            confirmed = max(_wall_time(restore["observed_ns"]), classified_at)
            # Close exposure at the verified fault, rather than the later poll.
            # Include the event in the model's half-open interval.
            end = occurred_at + timedelta(microseconds=1)
            if end > cutoff:
                unknown.append(incident_id)
                continue
            spans[key] = replace(window, end=end, observed_at=max(end, window.observed_at, observed_at))
            incidents.append(NodeIncident(incident_id, node, occurred_at, observed_at, confirmed, True, True, identity))
        return RiskHistorySnapshot(tuple(spans.values()), tuple(incidents), self._scored(spans, cutoff),
                                   tuple(sorted(unknown)))

    def _scored(self, spans, cutoff):
        samples = defaultdict(dict)
        for row in self._records("scores"):
            observed = _wall_time(row["observed_ns"])
            same_units = (row["score_scale"], row["decay_half_life_hours"]) == (
                self.config.score_scale, self.config.decay_half_life_hours,
            )
            if observed > cutoff:
                continue
            telemetry = row.get("telemetry", {})
            for node, score in row["scores"].items():
                records = telemetry.get(node, {})
                samples[(row["run"], row["generation"], node)][observed] = (
                    score if same_units else None, records,
                )

        result = []
        for key, span in spans.items():
            observations = sorted(samples[key].items())
            for index, (observed, (score, records)) in enumerate(observations):
                next_at = observations[index + 1][0] if index + 1 < len(observations) else span.end
                start, end = max(span.start, observed), min(span.end, next_at)
                if start >= end:
                    continue
                available = {}
                for record in records.values():
                    collected = _utc(datetime.fromisoformat(record["collected_at"]))
                    expires = _utc(datetime.fromisoformat(record["expires_at"]))
                    if collected <= observed < expires:
                        for name, value in record["normalized"].items():
                            if name in _TELEMETRY_FEATURES and 0 <= value <= 1:
                                available[name] = (value, expires)
                boundaries = [start, *sorted({until for _, until in available.values() if start < until < end}), end]
                for beginning, ending in zip(boundaries, boundaries[1:]):
                    features = {name: value for name, (value, until) in available.items() if beginning < until}
                    if features or (score is not None and 0 <= score <= 1):
                        result.append(ScoredExposure(replace(span, start=beginning, end=ending),
                                                     observed, score, features))
        return tuple(result)


def normalize_score(score: float | None, scale: float) -> float | None:
    return None if score is None else min(_rate(score) / scale, 1.0)


def fit_score_calibration(base: RiskEstimate, windows: Iterable[ScoredExposure],
                          incidents: Iterable[NodeIncident], *, as_of: datetime,
                          min_events: int) -> NodeCalibration | None:
    return fit_risk_calibration(base, windows, incidents, ("score",), as_of=as_of, min_events=min_events)


def _calibration_step(information, gradient):
    """Solve a small information system, rejecting unidentified coefficients."""
    size = len(gradient)
    rows = [list(row) + [value] for row, value in zip(information, gradient)]
    tolerance = max(abs(rows[index][index]) for index in range(size)) * 1e-9
    for index in range(size):
        pivot = max(range(index, size), key=lambda other: abs(rows[other][index]))
        if abs(rows[pivot][index]) <= tolerance:
            return None
        rows[index], rows[pivot] = rows[pivot], rows[index]
        for below in range(index + 1, size):
            fraction = rows[below][index] / rows[index][index]
            for column in range(index + 1, size + 1):
                rows[below][column] -= fraction * rows[index][column]
    step = [0.0] * size
    for index in reversed(range(size)):
        known = fsum(rows[index][column] * step[column] for column in range(index + 1, size))
        step[index] = (rows[index][-1] - known) / rows[index][index]
    return step


def _poisson_fit(exposure, events, base_rate):
    totals = tuple(fsum(values) for values in zip(*events))
    if any(total <= 0 for total in totals):
        return None
    size = len(totals)
    betas = (0.0,) * size

    def expected(coefficients):
        return [base_rate * hours * exp(fsum(beta * value for beta, value in zip(coefficients, values)))
                for values, hours in exposure]

    def likelihood(coefficients, counts):
        return fsum(beta * total for beta, total in zip(coefficients, totals)) - fsum(counts)

    for _ in range(40):
        counts = expected(betas)
        gradient = [totals[i] - fsum(weight * values[i] for ((values, _), weight) in zip(exposure, counts))
                    for i in range(size)]
        information = [[fsum(weight * values[i] * values[j] for ((values, _), weight) in zip(exposure, counts))
                        for j in range(size)] for i in range(size)]
        direction = _calibration_step(information, gradient)
        if direction is None:
            return None
        if max(map(abs, direction)) < 1e-7:
            return betas
        current = likelihood(betas, counts)
        for i in range(20):
            candidate = tuple(beta + increase / 2**i for beta, increase in zip(betas, direction))
            if max(map(abs, candidate)) < 64 and likelihood(candidate, expected(candidate)) >= current:
                betas = candidate
                break
        else:
            return None
    return None


def fit_risk_calibration(base: RiskEstimate, windows: Iterable[ScoredExposure],
                         incidents: Iterable[NodeIncident], feature_names: tuple[str, ...], *,
                         as_of: datetime, min_events: int) -> NodeCalibration | None:
    """Fit a prospective Poisson model with node-hours and the pooled base as offsets."""
    if base.scope != "node_rollback" or not base.rate or not feature_names:
        return None
    cutoff = _utc(as_of)
    intervals = defaultdict(list)
    for window in windows:
        span = window.interval
        observed = {"score": window.normalized_score, **window.features}
        values = tuple(observed.get(name) for name in feature_names)
        if (_utc(window.score_at) <= _utc(span.start) < _utc(span.end) <= _utc(span.observed_at) <= cutoff
                and all(value is not None and 0 <= value <= 1 for value in values)):
            intervals[span.node].append((window, values))
    eligible = []
    by_attempt = defaultdict(list)
    for items in intervals.values():
        items.sort(key=lambda item: item[0].interval.start)
        if any(left[0].interval.end > right[0].interval.start for left, right in zip(items, items[1:])):
            # Avoid counting the same physical node-hour twice in the fit.
            continue
        eligible.extend(items)
        for window, values in items:
            span = window.interval
            by_attempt[(span.node, span.attempt_id)].append((window, values))
    if not eligible or any(len(set(values)) < 2 for values in zip(*(values for _, values in eligible))):
        return None

    labels = {}
    for incident in incidents:
        if (incident.independent_node_fault is not True or incident.rolled_back is not True
                or incident.label_observed_at is None
                or not _utc(incident.occurred_at) <= _utc(incident.observed_at)
                <= _utc(incident.label_observed_at) <= cutoff):
            continue
        for item, values in by_attempt.get((incident.node, incident.attempt_id), ()):
            if item.score_at < incident.occurred_at and item.interval.start <= incident.occurred_at < item.interval.end:
                row = (values, incident.label_observed_at)
                if labels.setdefault(incident.incident_id, row) != row:
                    return None
                break
    if len(labels) < max(min_events, len(feature_names) + 1):
        return None

    exposure = [
        (values, (item.interval.end - item.interval.start).total_seconds() / 3600.0)
        for item, values in eligible
    ]
    coefficients = _poisson_fit(exposure, [values for values, _ in labels.values()], base.rate)
    if coefficients is None:
        return None
    betas = dict(zip(feature_names, coefficients))
    fit_end = max(item.interval.end for item, _ in eligible)
    available = max(max(item.interval.observed_at for item, _ in eligible),
                    max(observed for _, observed in labels.values()))
    source = "historical_score_poisson_v1" if feature_names == ("score",) else "historical_telemetry_poisson_v1"
    return NodeCalibration(base.rate, betas.pop("score", None), betas, fit_end, available, source,
                           len(labels), fsum(hours for _, hours in exposure))


def _model_mode(features):
    health = any(name in _HEALTH_FEATURES for name in features)
    hardware = any(name in _HARDWARE_FEATURES for name in features)
    if hardware:
        return "D" if health else "C"
    return "B" if health else "A"


def _calibration_record(calibration):
    if calibration is None:
        return None
    return {"source": calibration.source, "version": 1, "score_beta": calibration.score_beta,
            "feature_betas": dict(calibration.feature_betas), "events": calibration.events,
            "exposure_hours": calibration.exposure_hours, "fit_end": calibration.fit_end.isoformat(),
            "available_at": calibration.available_at.isoformat()}


def _node_choice(eligible, normalized, validity, as_of, base, fit_for):
    available = tuple(feature for feature in eligible if normalized.get(feature) is not None
                      and (feature not in validity or as_of < validity[feature]))
    subsets = (item for size in range(len(available), 0, -1) for item in combinations(available, size))
    ranked = sorted(subsets, key=lambda item: (_model_mode(item) == "D", len(item)), reverse=True)
    estimate, applied, calibration = base, (), None
    for keys in ranked:
        candidate = fit_for(keys)
        proposal = adjusted_node_rate(candidate, normalized_score=normalized.get("score"),
                                      features=normalized, score_at=as_of, features_at=as_of, as_of=as_of)
        if proposal.valid:
            estimate, applied, calibration = proposal, keys, candidate
            break
    mode = _model_mode(applied)
    adjustment = "score" if applied == ("score",) else {"A": "base", "B": "health",
                                                       "C": "hardware", "D": "joint"}[mode]
    until = min((validity[feature] for feature in applied if feature in validity), default=None)
    fields = dict(mode=mode, applied_features=applied, calibration=_calibration_record(calibration),
                  adjustment=adjustment, available_features=available, rollback_per_hour=estimate.rate)
    return until, estimate, fields


def select_task_risk(fallback: RiskEstimate | None, view: ClusterManagerView | None,
                     history: RiskHistorySnapshot, config: ClusterRiskConfig, *, as_of: datetime, alternatives=None):
    """Select a complete task rollback rate or preserve the original task-level input."""
    detail = {
        "original_task_rate": fallback.rate if fallback is not None else None,
        "original_source": fallback.source if fallback is not None else None,
        "blacklist_status": view.blacklist_status if view is not None else "unavailable",
        "snapshot_status": view.snapshots_status if view is not None else "unavailable",
        "blacklist_last_updated": view.last_updated.isoformat() if view and view.last_updated else None,
        "shared_rollback_per_hour": config.shared_rollback_per_hour,
        "score_scale": config.score_scale,
        "experiment": config.experiment,
        "requested_mode": config.risk_mode,
        "nodes": {
            name: {"status": value.status, "persisted_score": value.persisted_score,
                   "score": value.score, "normalized_score": normalize_score(value.score, config.score_scale),
                   "fault_records": len(value.faults)}
            for name, value in (view.nodes.items() if view is not None else ())
        },
    }

    def choose(estimate, reason):
        detail.update(reason=reason, source=estimate.source if estimate is not None else None,
                      task_rollback_per_hour=estimate.rate if estimate is not None else None)
        return estimate, detail

    if view is None or (view.blacklist_status != "ok" and not config.uses_telemetry):
        return choose(fallback, "missing_blacklist" if view and view.blacklist_status == "missing"
                      else "blacklist_unavailable")
    if not view.nodes:
        return choose(fallback, "unknown_training_nodes")
    if config.uses_telemetry:
        detail["hardware_summary_status"] = view.summary_status
        detail["hardware_summary_timestamp"] = view.hardware_summary.get("timestamp") if view.hardware_summary else None
        detail["node_status_source"] = view.health_status
        for name, fields in detail["nodes"].items():
            sources = {"hardware": view.hardware.get(name), "health": view.health.get(name)}
            fields["telemetry"] = {
                source: sample.as_record() | {"status": "ok" if sample.usable_at(as_of) else "stale"}
                for source, sample in sources.items() if sample is not None
            }
            fields["hardware_status"] = view.hardware_status.get(name, "not_configured")
            fields["health_status"] = fields["telemetry"].get("health", {}).get(
                "status", "missing_node" if view.health_status == "ok" else view.health_status)
    if config.shared_rollback_per_hour is None:
        return choose(fallback, "missing_shared_risk")
    if history.unknown_incidents or not config.coverage_confirmed:
        detail["unclassified_incidents"] = len(history.unknown_incidents)
        return choose(fallback, "unverified_history")

    base = pooled_node_base_rate(history.exposures, history.incidents, as_of=as_of,
                                 source="ftccl_node_history", coverage_confirmed=True)
    detail["base"] = asdict(base)
    if not base.valid:
        return choose(fallback, "insufficient_node_history")
    if base.exposure_hours < config.min_node_hours:
        return choose(fallback, "not_enough_hours")

    allowed = {"A": (), "B": _HEALTH_FEATURES, "C": _HARDWARE_FEATURES,
               "D": (*_HEALTH_FEATURES, *_HARDWARE_FEATURES)}
    eligible = allowed["D" if config.risk_mode == "auto" else config.risk_mode]
    if not config.uses_telemetry:
        eligible = ("score",)
    fitted = {}

    def fit_for(keys):
        if keys not in fitted:
            if keys == ("score",) and config.experimental_score_beta is not None:
                fitted[keys] = NodeCalibration(base.rate, config.experimental_score_beta, {}, as_of, as_of,
                                               "experimental_config")
            else:
                fitted[keys] = fit_risk_calibration(base, history.scored, history.incidents, keys,
                                                    as_of=as_of, min_events=config.min_calibration_events)
        return fitted[keys]

    expires = []
    estimates = {}
    for name, fields in detail["nodes"].items():
        normalized = {"score": fields["normalized_score"]}
        validity = {}
        for sample in (view.hardware.get(name), view.health.get(name)):
            if sample is not None and sample.usable_at(as_of):
                normalized.update(sample.normalized)
                validity.update({feature: sample.expires_at for feature in sample.normalized})
        initial = _node_choice(eligible, normalized, validity, as_of, base, fit_for)
        until, estimate, updates = initial
        fields.update(updates)
        estimates[name] = estimate
        if until is not None:
            expires.append(until)
        if alternatives is not None:
            choices = [initial]
            # Each entry drops at least one feature from the previous entry.
            while until is not None:
                choice = _node_choice(eligible, normalized, validity, until, base, fit_for)
                choices.append(choice)
                until = choice[0]
            alternatives[name] = choices
    detail["calibration"] = _calibration_record(fitted.get(("score",)))
    if expires:
        detail["telemetry_valid_until"] = min(expires).isoformat()
    combined = aggregate_task_rate(estimates, shared_rollback_per_hour=config.shared_rollback_per_hour)
    source = "cluster_manager_experiment" if config.experiment else "cluster_manager"
    combined = replace(combined, source=source, events=base.events, exposure_hours=base.exposure_hours)
    adjustments = {fields["adjustment"] for fields in detail["nodes"].values()}
    reason = "telemetry_nodes" if adjustments & {"health", "hardware", "joint"} else (
        "scored_nodes" if "score" in adjustments else "base_nodes")
    return choose(combined, reason)


class RuntimeClusterRisk:
    """The control boundary can keep using its fallback while shared files are read."""

    def __init__(self, config: ClusterRiskConfig, run: str, generation: int, *,
                 max_age_seconds: float, on_restore=None):
        from .cluster_manager_adapter import ClusterManagerAdapter

        self.config = config
        self.run = run
        self.generation = generation
        self.max_age_ns = max_age_seconds * 1e9
        self.adapter = ClusterManagerAdapter(
            Path(config.blacklist_path) if config.blacklist_path is not None else None,
            Path(config.node_snapshots_path) if config.node_snapshots_path is not None else None,
            naive_timezone=config.naive_timezone, decay_half_life_hours=config.decay_half_life_hours,
            hw_summary=Path(config.hw_summary_path) if config.hw_summary_path is not None else None,
            hw_detail=Path(config.hw_detail_dir) if config.hw_detail_dir is not None else None,
            node_status=Path(config.node_status_path) if config.node_status_path is not None else None,
            max_hardware_age_seconds=config.max_hardware_age_seconds,
            max_health_age_seconds=config.max_health_age_seconds,
        )
        self.history = RiskHistory(config)
        self.requests = Queue(maxsize=1)
        self.request = None
        self.ready = None
        Thread(target=self._serve, args=(on_restore,), name="ftccl-cluster-risk", daemon=True).start()

    def _serve(self, on_restore):
        if on_restore is not None:
            on_restore(self.history)
        while (request := self.requests.get()) is not None:
            nodes, observed_ns = request
            details = {}
            alternatives = {}
            available_ns = None
            view = None
            try:
                as_of = _wall_time(observed_ns)
                view = self.adapter.read(nodes, as_of=as_of)
                available_ns = time.time_ns()
                history = (self.history.read(as_of=as_of) if view.blacklist_status == "ok" or self.config.uses_telemetry
                           else RiskHistorySnapshot())
                estimate, details = select_task_risk(None, view, history, self.config, as_of=as_of,
                                                     alternatives=alternatives)
            except (OSError, KeyError, ValueError, TypeError, OverflowError) as error:
                _LOG.warning("Cluster Manager risk data unavailable: %s", error)
                estimate, details = None, {"reason": "history_or_cm_unavailable"}
            try:
                scores = {node: normalize_score(view.nodes[node].score, self.config.score_scale) if view else None
                          for node in nodes}
                telemetry = {}
                if view:
                    for node in nodes:
                        samples = {"hardware": view.hardware.get(node), "health": view.health.get(node)}
                        if any(samples.values()):
                            telemetry[node] = {key: item.as_record() for key, item in samples.items() if item}
                if telemetry:
                    self.history.record_scores(self.run, self.generation, available_ns, scores, telemetry=telemetry)
                else:
                    self.history.record_scores(self.run, self.generation, available_ns or time.time_ns(), scores)
            except OSError as error:
                _LOG.warning("Unable to persist Cluster Manager score observation: %s", error)
            self.ready = (request, estimate, details, alternatives)

    def poll(self, fallback: RiskEstimate | None, nodes: tuple[str, ...], now_ns: int):
        ready = self.ready
        outstanding = self.request is not None and (ready is None or ready[0] is not self.request)
        if not outstanding:
            self.request = (nodes, now_ns)
            self.requests.put_nowait(self.request)
        stalled = outstanding and not 0 <= now_ns - self.request[1] <= self.max_age_ns
        estimate = None
        detail = {"reason": "cluster_manager_pending", "nodes": {node: {"status": "pending"} for node in nodes}}
        if ready is not None and ready[0][0] == nodes and ready[0][1] <= now_ns and not stalled:
            estimate, detail = ready[1], dict(ready[2], evaluated_at_ns=ready[0][1])
            expires_at = detail.get("telemetry_valid_until")
            if expires_at is not None:
                as_of = _wall_time(now_ns)
                if as_of >= datetime.fromisoformat(expires_at):
                    estimate, detail = self._at_expiry(estimate, detail, ready[3], as_of)
        elif stalled:
            detail["reason"] = "cluster_manager_refresh_stalled"
        elif ready is not None:
            detail["reason"] = "cluster_manager_changed_layout_or_clock"
        selected = estimate if estimate is not None else fallback
        detail.update(
            original_task_rate=fallback.rate if fallback is not None else None,
            original_source=fallback.source if fallback is not None else None,
            source=selected.source if selected is not None else None,
            task_rollback_per_hour=selected.rate if selected is not None else None,
        )
        return selected, detail

    def _at_expiry(self, estimate, detail, alternatives, as_of):
        estimates, evidence, expirations = {}, {}, []
        for name, choices in alternatives.items():
            until, estimates[name], updates = next(choice for choice in choices if choice[0] is None or as_of < choice[0])
            if until is not None:
                expirations.append(until)
            fields = detail["nodes"][name] | updates
            telemetry = {}
            for source, record in fields.get("telemetry", {}).items():
                status = "stale" if as_of >= datetime.fromisoformat(record["expires_at"]) else record["status"]
                telemetry[source] = record | {"status": status}
                fields[f"{source}_status"] = status
            evidence[name] = fields | {"telemetry": telemetry}
        combined = aggregate_task_rate(estimates, shared_rollback_per_hour=self.config.shared_rollback_per_hour)
        detail.update(reason="telemetry_expiry_recalculated", nodes=evidence)
        if expirations:
            detail["telemetry_valid_until"] = min(expirations).isoformat()
        else:
            detail.pop("telemetry_valid_until")
        return replace(estimate, rate=combined.rate), detail

    def close(self):
        try:
            self.requests.get_nowait()
        except Empty:
            pass
        self.requests.put_nowait(None)
