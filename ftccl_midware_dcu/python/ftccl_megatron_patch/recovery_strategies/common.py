# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Shared arithmetic and measured inputs; policies live in individual strategies."""
from dataclasses import dataclass
from math import isfinite

from ..recovery_strategy import Feasibility, Throughput, number


def feasible(context, candidate, name, checks, *, saved_progress=False):
    if candidate is None:
        return Feasibility(("candidate unavailable",))
    reasons = [f"{key} is not satisfied" for key in checks if not getattr(candidate, key)]
    if saved_progress:
        saved = candidate.saved_work
        if saved is None or not isfinite(saved) or not 0 <= saved <= context.completed_work:
            reasons.append("checkpoint progress is unknown or outside committed progress")
    elif candidate.recoverable_work != context.completed_work:
        reasons.append("latest committed state is unavailable")
    if not reasons and not candidate.configuration.strip():
        raise ValueError(f"{name}: post-recovery configuration must be specified")
    return Feasibility(tuple(reasons))


@dataclass(frozen=True)
class ProfileSpec:
    cost_type: type
    phases: tuple[str, ...]
    uses_state: bool
    observe: object

    def validate(self, name, value):
        if name not in self.phases:
            raise ValueError(f"unknown recovery phase {name}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be numeric")
        return number(name, value, positive=name == "bandwidth_bytes_per_second")

    def cost(self, record, configuration, state_bytes):
        if record is None or any(key not in record for key in self.phases) or "throughput" not in record:
            return None
        if self.uses_state and state_bytes is None:
            return None
        values = {key: record[key] for key in self.phases}
        if self.uses_state:
            values["state_bytes"] = state_bytes
        return self.cost_type(**values, throughput=Throughput(record["throughput"], "samples", configuration))


class SnapshotStrategy:
    def candidate(self, context):
        if self.name not in context.candidates and context.runtime is not None:
            context.candidates[self.name] = self.prepare(context.runtime)
        return context.candidates.get(self.name)

    def inputs(self, context, topology=None, state_bytes=None):
        candidate = self.candidate(context)
        if self.name in context.estimates:
            cost = context.estimates[self.name]
        elif context.runtime is not None:
            cost = context.runtime.model.costs(
                {self.name: topology}, {self.name: state_bytes} if self.profile.uses_state else {})[self.name]
        else:
            cost = None
        if cost is None:
            raise ValueError(f"{self.name}: missing cost estimate for feasible strategy")
        rate = cost.throughput
        if rate.work_unit != context.work_unit or rate.configuration != candidate.configuration:
            raise ValueError(f"{self.name}: throughput unit/configuration does not match candidate")
        number(f"{self.name}.throughput", rate.work_per_second, positive=True)
        return cost, rate.work_per_second


def transfer_bandwidth(root, decision, records):
    seconds = max(record["load_seconds"] for record in records)
    size = sum((root / f"iteration.{decision['source_iteration']}/snapshot.{record['rank']}.pt").stat().st_size
               for record in records)
    return {"bandwidth_bytes_per_second": size / seconds} if seconds > 0 and size > 0 else {}
