# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Measured cost inputs for the CAR recovery policy."""

import copy
import hashlib
import json
from math import isfinite

from .recovery_strategy import default_registry


_SCHEMA = "ftccl.car.profile.v1"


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


class CostModel:
    """Store and update measurements for exact CAR configurations."""

    def __init__(self, data: dict, *, registry=None):
        self.registry = default_registry() if registry is None else registry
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

    def _validate_record(self, identifier, record):
        if not isinstance(identifier, str) or not isinstance(record, dict):
            raise ValueError("each profile configuration must be an object")
        if set(record) - {"topology", "throughput", *(name for name, _ in self.registry.items())}:
            raise ValueError("profile configuration contains unknown fields")
        topology = record.get("topology")
        if not isinstance(topology, dict):
            raise ValueError("profile configuration topology must be a dictionary")
        if configuration_id(topology) != identifier:
            raise ValueError("profile configuration id does not match topology")
        if "throughput" in record:
            _number("throughput", record["throughput"], positive=True)
        for strategy, implementation in self.registry.items():
            if strategy not in record:
                continue
            measurements = record[strategy]
            if not isinstance(measurements, dict):
                raise ValueError(f"{strategy} measurements must be a dictionary")
            profile = getattr(implementation, "profile", None)
            if profile is None and measurements:
                raise ValueError(f"{strategy} has no measurement adapter")
            for name, value in measurements.items():
                profile.validate(name, value)

    def costs(self, topologies: dict[str, dict], state_bytes: dict[str, int]) -> dict:
        """Build measured inputs through each registered strategy's profile adapter."""
        if not isinstance(topologies, dict) or not isinstance(state_bytes, dict):
            raise ValueError("topologies and state_bytes must be dictionaries")
        registered = dict(self.registry.items())
        for name in set(topologies) | set(state_bytes):
            self.registry[name]
        for strategy, value in state_bytes.items():
            spec = getattr(registered[strategy], "profile", None)
            if spec is None or not spec.uses_state:
                raise ValueError(f"{strategy}: unexpected state bytes")
            _state_bytes(f"{strategy}.state_bytes", value)
        result = {name: None for name in registered}
        for name, topology in topologies.items():
            spec = getattr(registered[name], "profile", None)
            if spec is None:
                continue
            identifier = configuration_id(topology)
            record = self._data["configurations"].get(identifier)
            if record is None or "throughput" not in record or name not in record:
                continue
            measurements = dict(record[name], throughput=record["throughput"])
            result[name] = spec.cost(measurements, identifier, state_bytes.get(name))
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
        spec = getattr(self.registry[strategy], "profile", None)
        if spec is None:
            raise ValueError(f"{strategy} has no measurement adapter")
        if not isinstance(phases, dict):
            raise ValueError("recovery phases must be a dictionary")
        validated = {
            name: spec.validate(name, value)
            for name, value in phases.items()
        }
        self._record(topology).setdefault(strategy, {}).update(validated)

    def to_dict(self) -> dict:
        return copy.deepcopy(self._data)


__all__ = ["CostModel", "configuration_id"]
