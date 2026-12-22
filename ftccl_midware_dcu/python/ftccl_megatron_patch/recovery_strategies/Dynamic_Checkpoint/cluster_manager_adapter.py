# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Read Cluster Manager's persisted risk and monitoring records."""

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
from math import exp, isfinite, log
from pathlib import Path
from zoneinfo import ZoneInfo


# BlacklistConfig defaults used by NodePoolProxy. Current records carry both
# scoring inputs themselves. The weights and uptime formula cover older records.
DEFAULT_DECAY_HALF_LIFE_HOURS = 72.0
DEFAULT_HARDWARE_AGE_SECONDS = 600
DEFAULT_HEALTH_AGE_SECONDS = 360
_LEGACY_WEIGHTS = {1: 10.0, 2: 100.0, 3: 30.0}
_MANUAL_FAULT = 4


def _number(value):
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError("Expected a finite, nonnegative Cluster Manager value")
    return float(value)


def _timestamp(value, naive_zone):
    if type(value) in (int, float):
        return datetime.fromtimestamp(_number(value), timezone.utc)
    instant = datetime.fromisoformat(value)
    if instant.utcoffset() is None:
        if naive_zone is None:
            raise ValueError("Configure the Cluster Manager timezone for its local timestamps")
        instant = instant.replace(tzinfo=naive_zone)
    return instant.astimezone(timezone.utc)


@dataclass(frozen=True)
class FaultRecord:
    fault_type: int
    timestamp: datetime
    error_code: str | int | None
    hcu_id: int | None
    micro_step: int | None
    base_score: float
    uptime_penalty: float

    @classmethod
    def parse(cls, row, naive_zone):
        fault_type = row["fault_type"]
        if type(fault_type) is not int or fault_type not in (1, 2, 3, _MANUAL_FAULT):
            raise ValueError("Unknown Cluster Manager fault type")
        base = _number(row.get("base_score", 0))
        penalty = _number(row.get("uptime_penalty", 0))
        if not base and fault_type != _MANUAL_FAULT:
            # ScoringEngine.compute_score's backwards compatibility branch.
            base = _LEGACY_WEIGHTS[fault_type]
            uptime = row.get("uptime_hours")
            penalty = 0.0 if uptime is None else 0.5 * base / (1.0 + _number(uptime) / 24.0)
        code, hcu, step = (row.get(name) for name in ("error_code", "HCU_id", "micro_step"))
        if ((code is not None and type(code) not in (str, int))
                or any(value is not None and type(value) is not int for value in (hcu, step))):
            raise ValueError("Invalid Cluster Manager fault identifiers")
        return cls(fault_type, _timestamp(row["timestamp"], naive_zone), code, hcu, step, base, penalty)


@dataclass(frozen=True)
class NodeScore:
    status: str
    persisted_score: float | None = None
    score: float | None = None
    faults: tuple[FaultRecord, ...] = ()


@dataclass(frozen=True)
class TrainingSnapshot:
    released_at: datetime
    running_nodes: tuple[str, ...]
    first_iter: int | None
    last_iter: int | None
    first_iter_at: datetime | None
    last_iter_at: datetime | None


@dataclass(frozen=True)
class TelemetrySample:
    collected_at: datetime
    expires_at: datetime
    raw: dict
    normalized: dict[str, float]

    def usable_at(self, as_of):
        return self.collected_at <= as_of < self.expires_at

    def as_record(self):
        return {"collected_at": self.collected_at.isoformat(), "expires_at": self.expires_at.isoformat(),
                "raw": self.raw, "normalized": self.normalized}


@dataclass(frozen=True)
class ClusterManagerView:
    blacklist_status: str
    last_updated: datetime | None
    snapshots_status: str
    nodes: dict[str, NodeScore]
    snapshots: tuple[TrainingSnapshot, ...]
    summary_status: str = "not_configured"
    hardware_summary: dict | None = None
    hardware_status: dict[str, str] = field(default_factory=dict)
    hardware: dict[str, TelemetrySample] = field(default_factory=dict)
    health_status: str = "not_configured"
    health: dict[str, TelemetrySample] = field(default_factory=dict)


def _monitor_rows(path):
    """Read a JSON object or the native append-only JSONL files."""
    with path.open(encoding="utf-8") as stream:
        contents = stream.read()
    if not contents.strip():
        return ()
    try:
        rows = [json.loads(contents)]
    except json.JSONDecodeError:
        rows = []
        for line in contents.splitlines(keepends=True):
            if not line.endswith("\n") or not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    maps = tuple(row for row in rows if isinstance(row, dict))
    if not maps:
        raise ValueError("No complete Cluster Manager monitor records")
    return maps


def _measured_values(record, fields):
    if not isinstance(record, dict):
        return {}
    return {name: value for name in fields if type(value := record.get(name)) in (int, float)
            and isfinite(value) and value >= 0}


def _hardware_values(row):
    hcu = row.get("hcu")
    cards = ({name: _measured_values(card, ("vram", "power", "use", "available")) for name, card in hcu.items()
              if name.startswith("card") and name[4:].isdigit()}
             if isinstance(hcu, dict) else {})
    cards = {name: record for name, record in cards.items() if any(record.values())}
    mem = row.get("mem")
    memory = ({name: _measured_values(mem.get(name), ("used", "total")) for name in ("Mem", "Swap")}
              if isinstance(mem, dict) else {})
    memory = {name: record for name, record in memory.items() if record}
    normalized = {}
    # FaultDetection._parse_hcu_output stores percentages in vram and use.
    # A card's available value is measured in MiB.
    for feature, key in (("hcu_vram", "vram"), ("hcu_utilization", "use")):
        values = [card[key] for card in cards.values() if key in card and card[key] <= 100]
        if values:
            normalized[feature] = max(values) / 100
    for feature, key in (("cpu_memory", "Mem"), ("swap", "Swap")):
        values = memory.get(key, {})
        used, total = values.get("used"), values.get("total", 0)
        if total > 0 and used is not None and used <= total:
            normalized[feature] = used / total
    return {"hcu": cards, "mem": memory}, normalized


class _FileCache:
    def __init__(self, path, parse):
        self.path = path
        self.parse = parse
        self.signature = None
        self.value = None
        self.status = "missing"

    def read(self):
        if self.path is None:
            return None, "not_configured"
        try:
            stat = self.path.stat()
            signature = (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
            if signature == self.signature:
                return self.value, self.status
            try:
                self.value = self.parse(self.path)
                self.status = "ok"
            except (ValueError, TypeError, KeyError, OverflowError):
                self.value, self.status = None, "invalid"
            self.signature = signature
            return self.value, self.status
        except OSError as error:
            self.signature, self.value = None, None
            self.status = "missing" if isinstance(error, FileNotFoundError) else "unreadable"
            return None, self.status


class ClusterManagerAdapter:
    def __init__(self, blacklist: Path | None, snapshots: Path | None, *,
                 naive_timezone: str | None, decay_half_life_hours: float | None = None,
                 hw_summary: Path | None = None, hw_detail: Path | None = None,
                 node_status: Path | None = None, max_hardware_age_seconds=DEFAULT_HARDWARE_AGE_SECONDS,
                 max_health_age_seconds=DEFAULT_HEALTH_AGE_SECONDS):
        self.naive_zone = ZoneInfo(naive_timezone) if naive_timezone is not None else None
        half_life = DEFAULT_DECAY_HALF_LIFE_HOURS if decay_half_life_hours is None else _number(decay_half_life_hours)
        if not half_life:
            raise ValueError("Cluster Manager half-life must be positive")
        self.decay = log(2) / max(half_life, 0.1)
        self.blacklist = _FileCache(blacklist, self._load_blacklist)
        self.snapshots = _FileCache(snapshots, self._load_snapshots)
        self.summary = _FileCache(hw_summary, self._load_hw_summary)
        self.health = _FileCache(node_status, self._load_health)
        self.hw_detail = hw_detail
        self.hardware_age = timedelta(seconds=max_hardware_age_seconds)
        self.health_age = timedelta(seconds=max_health_age_seconds)
        self._detail_files = {}

    def _load_blacklist(self, path):
        data = json.loads(path.read_text(encoding="utf-8"))
        updated_at = _timestamp(data["last_updated"], self.naive_zone)
        if not isinstance(data["blacklist"], dict):
            raise ValueError("Cluster Manager blacklist must contain a node map")
        nodes = {}
        for name, node in data["blacklist"].items():
            try:
                if node["node_name"] != name or not name:
                    raise ValueError("Blacklist node key differs from the saved name")
                raw = _number(node["fault_score"])
                events = {}
                records = node["fault_records"]
                if not isinstance(records, list):
                    raise ValueError("Cluster Manager fault_records must be a list")
                for item in records:
                    event = FaultRecord.parse(item, self.naive_zone)
                    key = (event.fault_type, event.timestamp, str(event.error_code), event.hcu_id, event.micro_step)
                    previous = events.setdefault(key, event)
                    if previous != event:
                        raise ValueError("Duplicate fault has conflicting fields")
                nodes[name] = (raw, tuple(events.values()))
            except (ValueError, TypeError, KeyError, OverflowError):
                nodes[name] = None
        return updated_at, nodes

    def _load_snapshots(self, path):
        snapshots = {}
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                # NodePoolProxy appends newline-terminated entries in place.
                if not line.endswith("\n") or not line.strip():
                    continue
                entries = json.loads(line)
                if not isinstance(entries, dict):
                    raise ValueError("Snapshot line must contain a release-keyed object")
                for released, row in entries.items():
                    if not isinstance(row, dict):
                        raise ValueError("Snapshot entry must be an object")
                    release = _timestamp(row.get("release_time") or released, self.naive_zone)
                    nodes = row["running_nodes"]
                    if not isinstance(nodes, list) or any(not isinstance(node, str) or not node for node in nodes):
                        raise ValueError("Snapshot running_nodes must be a list of names")
                    first, last = (row.get(name) for name in ("first_iter", "last_iter"))
                    start, end = (row.get(name) for name in ("first_iter_time", "last_iter_time"))
                    snapshots[release] = TrainingSnapshot(
                        release, tuple(dict.fromkeys(nodes)), first, last,
                        None if start is None else _timestamp(start, self.naive_zone),
                        None if end is None else _timestamp(end, self.naive_zone),
                    )
        return tuple(snapshots[key] for key in sorted(snapshots))

    def _node_score(self, record, as_of):
        if record is None:
            return NodeScore("invalid_node")
        persisted, faults = record
        if any(fault.timestamp > as_of for fault in faults):
            return NodeScore("future_fault", persisted)
        # Replay ScoringEngine.compute_score from the persisted per-event terms.
        # The stored aggregate may predate the file's last_updated timestamp.
        score = sum(
            (fault.base_score + fault.uptime_penalty)
            * exp(-self.decay * (as_of - fault.timestamp).total_seconds() / 3600)
            for fault in faults if fault.fault_type != _MANUAL_FAULT
        )
        return NodeScore("scored" if faults else "no_fault_record", persisted, round(score, 2), faults)

    def _load_hw_summary(self, path):
        samples = {}
        for entry in _monitor_rows(path):
            for stamp, row in entry.items():
                if not isinstance(row, dict) or not isinstance(row.get("summary"), dict):
                    continue
                try:
                    at = _timestamp(row.get("timestamp", stamp), self.naive_zone)
                    samples[at] = row
                except (ValueError, TypeError, OverflowError):
                    continue
        return samples

    def _load_health(self, path):
        samples = {}
        for entry in _monitor_rows(path):
            for stamp, nodes in entry.items():
                if not isinstance(nodes, dict):
                    continue
                for name, row in nodes.items():
                    if not isinstance(row, dict) or row.get("status") not in ("normal", "abnormal"):
                        continue
                    try:
                        collected = _timestamp(row.get("timestamp", stamp), self.naive_zone)
                    except (ValueError, TypeError, OverflowError):
                        continue
                    source = row.get("source")
                    raw = {"status": row["status"], "source": source if isinstance(source, str) else None}
                    normalized = {"nhc_abnormal": float(row["status"] == "abnormal")}
                    samples.setdefault(name, {})[collected] = TelemetrySample(
                        collected, collected + self.health_age, raw, normalized,
                    )
        return samples

    def _load_hw_detail(self, path):
        row = json.loads(path.read_text(encoding="utf-8"))
        collected = _timestamp(row["timestamp"], self.naive_zone)
        raw, normalized = _hardware_values(row)
        if not any(raw.values()):
            raise ValueError("No usable Cluster Manager hardware fields")
        return row["node"], TelemetrySample(collected, collected + self.hardware_age, raw, normalized)

    def _node_hardware(self, node, as_of):
        if self.hw_detail is None:
            return None, "not_configured"
        if not node or Path(node).name != node or node == "..":
            return None, "invalid_node"
        try:
            paths = sorted((item for item in (self.hw_detail / node).iterdir() if item.suffix == ".json"),
                           reverse=True)
        except FileNotFoundError:
            return None, "missing"
        except OSError:
            return None, "unreadable"
        previous = self._detail_files.get(node, {})
        inspected = {}
        self._detail_files[node] = inspected
        failure = "missing"
        for path in paths:
            cache = previous.get(path) or _FileCache(path, self._load_hw_detail)
            inspected[path] = cache
            value, status = cache.read()
            if value is None:
                failure = status
                continue
            name, sample = value
            if name == node and sample.collected_at <= as_of:
                return sample, "ok" if sample.usable_at(as_of) else "stale"
            failure = "future_timestamp" if name == node else "invalid_node"
        return None, failure

    def read(self, nodes, *, as_of):
        nodes = tuple(nodes)
        blacklist, blacklist_status = self.blacklist.read()
        snapshots, snapshots_status = self.snapshots.read()
        visible = tuple(item for item in (snapshots or ()) if item.released_at <= as_of)
        known_nodes = {name for snapshot in visible for name in snapshot.running_nodes}
        updated_at, records = blacklist if blacklist is not None else (None, {})
        if updated_at is not None and updated_at > as_of:
            records, blacklist_status = {}, "future_timestamp"
        scores = {}
        for name in nodes:
            if blacklist_status != "ok":
                scores[name] = NodeScore("blacklist_unavailable")
            elif name in records:
                scores[name] = self._node_score(records[name], as_of)
            else:
                scores[name] = NodeScore("no_fault_record" if name in known_nodes else "missing_node")
        summaries, summary_status = self.summary.read()
        latest = max((stamp for stamp in (summaries or {}) if stamp <= as_of), default=None)
        summary = summaries[latest] if latest is not None else None
        if latest is not None and as_of >= latest + self.hardware_age:
            summary_status = "stale"
        statuses, hardware, health = {}, {}, {}
        records, health_status = self.health.read()
        for node in nodes:
            sample, statuses[node] = self._node_hardware(node, as_of)
            if sample is not None:
                hardware[node] = sample
            entries = (records or {}).get(node, {})
            latest = max((stamp for stamp in entries if stamp <= as_of), default=None)
            if latest is not None:
                health[node] = entries[latest]
        return ClusterManagerView(blacklist_status, updated_at, snapshots_status, scores, visible,
                                  summary_status, summary, statuses, hardware, health_status, health)
