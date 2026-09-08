"""Measured cost inputs for the CAR recovery policy."""

import copy
import hashlib
import json
from math import isfinite

from .car import BypassCost, CheckpointCost, MigrationCost, Throughput


_SCHEMA = "ftccl.car.profile.v1"
_PHASES = {
    "checkpoint": (
        "restart_seconds",
        "bandwidth_bytes_per_second",
        "init_seconds",
    ),
    "bypass": ("reconfigure_seconds", "adapt_seconds"),
    "migration": (
        "allocate_seconds",
        "bandwidth_bytes_per_second",
        "join_seconds",
        "adapt_seconds",
    ),
}
_CONFIGURATION_FIELDS = {"topology", "throughput", *_PHASES}


def configuration_id(topology: dict) -> str:
    """Return the SHA-256 ID for an exact topology and workload."""
    if not isinstance(topology, dict):
        raise ValueError("topology must be a dictionary")
    try:
        encoded = json.dumps(
            topology, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ValueError("topology must contain finite JSON values") from error
    return hashlib.sha256(encoded).hexdigest()


def _number(name: str, value, *, positive: bool = False):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
        or value < 0
        or (positive and value == 0)
    ):
        constraint = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be finite and {constraint}")
    return value


def _state_bytes(name: str, value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _validate_phase(strategy: str, name: str, value):
    if name not in _PHASES[strategy]:
        raise ValueError(f"{strategy}: unknown recovery phase {name}")
    return _number(
        f"{strategy}.{name}",
        value,
        positive=name == "bandwidth_bytes_per_second",
    )


class CostModel:
    """Store and update measurements for exact CAR configurations."""

    def __init__(self, data: dict):
        if not isinstance(data, dict) or data.get("schema") != _SCHEMA:
            raise ValueError(f"profile schema must be {_SCHEMA}")
        if set(data) != {"schema", "configurations"}:
            raise ValueError("profile must contain only schema and configurations")
        configurations = data.get("configurations")
        if not isinstance(configurations, dict):
            raise ValueError("profile configurations must be a dictionary")

        self._data = copy.deepcopy(data)
        for identifier, record in self._data["configurations"].items():
            self._validate_record(identifier, record)

    @staticmethod
    def _validate_record(identifier, record):
        if not isinstance(identifier, str) or not isinstance(record, dict):
            raise ValueError("each profile configuration must be an object")
        if set(record) - _CONFIGURATION_FIELDS:
            raise ValueError("profile configuration contains unknown fields")
        topology = record.get("topology")
        if not isinstance(topology, dict):
            raise ValueError("profile configuration topology must be a dictionary")
        if configuration_id(topology) != identifier:
            raise ValueError("profile configuration id does not match topology")
        if "throughput" in record:
            _number("throughput", record["throughput"], positive=True)
        for strategy, names in _PHASES.items():
            if strategy not in record:
                continue
            measurements = record[strategy]
            if not isinstance(measurements, dict):
                raise ValueError(f"{strategy} measurements must be a dictionary")
            unknown = set(measurements) - set(names)
            if unknown:
                raise ValueError(f"{strategy} contains unknown recovery phases")
            for name, value in measurements.items():
                _validate_phase(strategy, name, value)

    def costs(self, topologies: dict[str, dict], state_bytes: dict[str, int]) -> dict:
        """Return only complete estimates backed by exact measurements."""
        if not isinstance(topologies, dict) or not isinstance(state_bytes, dict):
            raise ValueError("topologies and state_bytes must be dictionaries")
        unknown_topologies = set(topologies) - set(_PHASES)
        unknown_state = set(state_bytes) - {"checkpoint", "migration"}
        if unknown_topologies or unknown_state:
            raise ValueError("unknown CAR strategy")
        for strategy, value in state_bytes.items():
            _state_bytes(f"{strategy}.state_bytes", value)

        result = {strategy: None for strategy in _PHASES}
        for strategy, required in _PHASES.items():
            if strategy not in topologies:
                continue
            identifier = configuration_id(topologies[strategy])
            record = self._data["configurations"].get(identifier)
            if record is None or "throughput" not in record:
                continue
            measurements = record.get(strategy)
            if not isinstance(measurements, dict) or any(
                name not in measurements for name in required
            ):
                continue
            if strategy in ("checkpoint", "migration") and strategy not in state_bytes:
                continue

            throughput = Throughput(record["throughput"], "samples", identifier)
            if strategy == "checkpoint":
                result[strategy] = CheckpointCost(
                    restart_seconds=measurements["restart_seconds"],
                    state_bytes=state_bytes[strategy],
                    bandwidth_bytes_per_second=measurements[
                        "bandwidth_bytes_per_second"
                    ],
                    init_seconds=measurements["init_seconds"],
                    throughput=throughput,
                )
            elif strategy == "bypass":
                result[strategy] = BypassCost(
                    reconfigure_seconds=measurements["reconfigure_seconds"],
                    adapt_seconds=measurements["adapt_seconds"],
                    throughput=throughput,
                )
            else:
                result[strategy] = MigrationCost(
                    allocate_seconds=measurements["allocate_seconds"],
                    state_bytes=state_bytes[strategy],
                    bandwidth_bytes_per_second=measurements[
                        "bandwidth_bytes_per_second"
                    ],
                    join_seconds=measurements["join_seconds"],
                    adapt_seconds=measurements["adapt_seconds"],
                    throughput=throughput,
                )
        return result

    def _record(self, topology: dict) -> dict:
        identifier = configuration_id(topology)
        record = self._data["configurations"].get(identifier)
        if record is None:
            record = {"topology": copy.deepcopy(topology)}
            self._data["configurations"][identifier] = record
        elif record["topology"] != topology:
            raise ValueError("configuration id collision")
        return record

    def observe_training(self, topology: dict, samples, seconds):
        samples = _number("samples", samples, positive=True)
        seconds = _number("seconds", seconds, positive=True)
        throughput = _number("throughput", samples / seconds, positive=True)
        self._record(topology)["throughput"] = throughput

    def observe_recovery(self, strategy: str, topology: dict, phases: dict):
        if strategy not in _PHASES:
            raise ValueError(f"unknown CAR strategy: {strategy}")
        if not isinstance(phases, dict):
            raise ValueError("recovery phases must be a dictionary")
        validated = {
            name: _validate_phase(strategy, name, value)
            for name, value in phases.items()
        }
        self._record(topology).setdefault(strategy, {}).update(validated)

    def to_dict(self) -> dict:
        return copy.deepcopy(self._data)


__all__ = ["CostModel", "configuration_id"]
