# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Opt-in absolute-step scheduling for Megatron Bridge checkpoints."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import timedelta
from functools import wraps
from hashlib import sha256
from importlib import import_module
from itertools import chain
import inspect
import json
import logging
from math import isfinite
import os
from pathlib import Path
import socket
import time

from .cost_model import inputs_from_profile, solve
from .profiler import summarize
from .recovery import CONFIG_ENV, CONTROL_ENV, PLAN_FILE, generation, record_confirmed_restore, write_record
from .risk_model import ClusterRiskConfig, RuntimeClusterRisk, explicit_task_rate, history_run_id


_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class ControlConfig:
    """All policy inputs come from the job's controller configuration."""

    evaluate_every_steps: int
    window_steps: int
    min_step_samples: int
    min_checkpoint_samples: int
    max_profile_age_seconds: float
    max_risk_age_seconds: float
    f_min: int
    f_max: int
    horizon_steps: int
    min_shorten_steps: int
    min_extend_steps: int
    shorten_cooldown_steps: int
    extend_cooldown_steps: int
    shorten_confirmations: int
    extend_confirmations: int
    risk_jump_fraction: float
    coordinator_rank: int
    coordination_timeout_seconds: float
    rollback_rate_per_hour: float | None = None
    risk_file: str | None = None
    cluster_manager: ClusterRiskConfig | None = None

    def __post_init__(self):
        for name in (
            "evaluate_every_steps", "window_steps", "min_step_samples", "min_checkpoint_samples",
            "f_min", "f_max", "horizon_steps", "min_shorten_steps", "min_extend_steps",
            "shorten_cooldown_steps", "extend_cooldown_steps", "shorten_confirmations",
            "extend_confirmations", "coordinator_rank",
        ):
            value = getattr(self, name)
            floor = 0 if name.endswith("cooldown_steps") or name == "coordinator_rank" else 1
            if type(value) is not int or value < floor:
                raise ValueError(f"{name} requires an integer >= {floor}")
        for name in (
            "max_profile_age_seconds", "max_risk_age_seconds",
            "risk_jump_fraction", "coordination_timeout_seconds",
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError(f"{name} requires a finite positive number")
        if not self.f_min <= self.f_max <= self.horizon_steps:
            raise ValueError("Expected f_min <= f_max <= horizon_steps")
        if max(self.min_step_samples, self.min_checkpoint_samples) > self.window_steps:
            raise ValueError("A minimum sample count exceeds window_steps")
        supplied = sum(value is not None for value in (self.rollback_rate_per_hour, self.risk_file))
        if supplied > 1 or (not supplied and self.cluster_manager is None):
            raise ValueError("Configure one original risk input, or enable Cluster Manager")
        if self.risk_file is not None and (not isinstance(self.risk_file, str) or not self.risk_file):
            raise ValueError("risk_file requires a path")
        if self.rollback_rate_per_hour is not None:
            if type(self.rollback_rate_per_hour) not in (int, float):
                raise ValueError("rollback_rate_per_hour requires a number")
            explicit_task_rate(self.rollback_rate_per_hour, scope="task_rollback")

    @classmethod
    def read(cls, source: Path):
        data = json.loads(source.read_text())
        if not isinstance(data, dict):
            raise ValueError("Controller configuration must be a JSON object")
        if isinstance(data.get("risk_file"), str) and data["risk_file"]:
            data["risk_file"] = str((source.parent / data["risk_file"]).resolve())
        if data.get("cluster_manager") is not None:
            data["cluster_manager"] = ClusterRiskConfig.read(data["cluster_manager"], source.parent)
        return cls(**data)


def read_risk(config: ControlConfig, now_ns: int):
    if config.risk_file is None:
        if config.rollback_rate_per_hour is not None:
            return explicit_task_rate(config.rollback_rate_per_hour, scope="task_rollback")
        return None
    observation = json.loads(Path(config.risk_file).read_text())
    if not isinstance(observation, dict):
        raise ValueError("Risk input must be a JSON object")
    if (observation.get("scope"), observation.get("unit")) != ("task_rollback", "1/hour"):
        raise ValueError("Risk input must be task_rollback in 1/hour")
    observed = observation.get("observed_ns")
    if type(observed) is not int or not 0 <= now_ns - observed <= config.max_risk_age_seconds * 1e9:
        raise ValueError("Risk input is stale or has an invalid observation time")
    if (type(observation.get("rate")) not in (int, float)
            or not isinstance(observation.get("source"), str) or not observation["source"]
            or observation.get("valid") is not True):
        raise ValueError("Risk input lacks a valid rate or source")
    estimate = explicit_task_rate(observation["rate"], scope="task_rollback")
    return replace(estimate, source=observation["source"],
                   conditions=f"Observed at {observed} Unix ns")


@dataclass(frozen=True)
class Plan:
    version: int
    interval: int
    last_trigger: int
    next_step: int
    effective_step: int

    def __post_init__(self):
        if (any(type(value) is not int or value < 0 for value in asdict(self).values())
                or not self.interval or self.next_step <= self.last_trigger):
            raise ValueError("Invalid absolute checkpoint plan")


@dataclass(frozen=True)
class Decision:
    plan: Plan
    reason: str
    candidate_interval: int | None = None
    cost: float | None = None


class Controller:
    """Apply an acknowledged plan and associate each save with its trigger-time plan."""

    def __init__(self, config: ControlConfig, *, initial_interval: int, start_step: int, snapshot=None):
        if type(initial_interval) is not int or initial_interval < 1:
            raise ValueError("Dynamic control requires a positive checkpoint.save_interval")
        self.config = config
        self.plan = Plan(0, initial_interval, start_step, start_step + initial_interval, start_step)
        self.durable_step = start_step
        self.pending = set()
        self.previous_rate = None
        self.proposal = None
        self.confirmations = 0
        if snapshot is not None:
            plan = Plan(**snapshot["plan"])
            if (snapshot.get("schema") != 1 or snapshot.get("checkpoint_step") != start_step
                    or snapshot.get("durable_step") != start_step
                    or plan.last_trigger != start_step or plan.effective_step > start_step
                    or plan.next_step != start_step + plan.interval
                    or (plan.version > 0 and not config.f_min <= plan.interval <= config.f_max)):
                raise ValueError("Save plan does not belong to the loaded checkpoint")
            self.plan = plan

    def due(self, step: int) -> bool:
        return step >= self.plan.next_step

    def hold(self, reason: str) -> Decision:
        self.proposal, self.confirmations = None, 0
        return Decision(self.plan, reason)

    def propose(self, step: int, rate: float, outcome) -> Decision:
        current = self.plan
        config = self.config
        if outcome.status != "ok":
            return self.hold(outcome.status)
        f = outcome.f_optimal
        candidate = next((row for row in outcome.candidates if row.f == f), None)
        if (type(f) is not int or not config.f_min <= f <= config.f_max
                or candidate is None or not candidate.feasible
                or candidate.J is None or not isfinite(candidate.J) or candidate.J <= 0):
            return self.hold("invalid_cost_output")
        before = self.previous_rate
        self.previous_rate = rate
        if current.interval == f:
            return self.hold("same_interval")

        shortening = f < current.interval
        minimum = config.min_shorten_steps if shortening else config.min_extend_steps
        if abs(current.interval - f) < minimum:
            return self.hold("minimum_adjustment")
        jump = (shortening and before is not None and rate > before
                and rate - before >= before * config.risk_jump_fraction)
        cooldown = config.shorten_cooldown_steps if shortening else config.extend_cooldown_steps
        stable = config.shorten_confirmations if shortening else config.extend_confirmations
        if not jump and step - current.effective_step < cooldown:
            return self.hold("cooldown")
        self.confirmations = self.confirmations + 1 if self.proposal == f else 1
        self.proposal = f
        if not jump and self.confirmations < stable:
            return Decision(current, "confirming", f, candidate.J)

        # A save that is already due keeps its admission at this boundary.
        next_step = current.next_step if self.due(step) else max(step + 1, current.last_trigger + f)
        updated = Plan(current.version + 1, f, current.last_trigger, next_step, step)
        self.proposal, self.confirmations = None, 0
        reason = "risk_increase" if jump else ("shortened" if shortening else "extended")
        return Decision(updated, reason, f, candidate.J)

    def apply(self, plan: Plan) -> None:
        if plan != self.plan and (
            plan.version != self.plan.version + 1 or plan.last_trigger != self.plan.last_trigger
            or plan.effective_step < self.plan.effective_step
            or not self.config.f_min <= plan.interval <= self.config.f_max
        ):
            raise ValueError("Inconsistent plan version or save boundary")
        self.plan = plan

    def trigger(self, step: int) -> Plan:
        if type(step) is not int or step <= self.plan.last_trigger:
            raise ValueError("Checkpoint step must advance")
        self.plan = replace(self.plan, last_trigger=step, next_step=step + self.plan.interval)
        self.pending.add(step)
        return self.plan

    def commit(self, issued: Plan, *, decided_ns=None, inputs=None):
        step = issued.last_trigger
        if step not in self.pending or step <= self.durable_step:
            raise ValueError("Commit does not match a pending checkpoint")
        self.pending.remove(step)
        self.durable_step = step
        return {"schema": 1, "checkpoint_step": step, "durable_step": step,
                "plan": asdict(issued), "decided_ns": decided_ns, "inputs": inputs}


class ProfileWindow:
    """Follow the current elastic generation and retain only recent timing samples."""

    def __init__(self, directory: Path, run: str, attempt: int, *, window_steps: int):
        self.directory = directory
        self.prefix = f"{sha256(run.encode()).hexdigest()[:16]}.g{attempt}."
        self.window_steps = window_steps
        self.offsets = {}
        self.rows = []

    def read(self):
        for path in sorted(self.directory.glob(f"{self.prefix}*.jsonl")):
            with path.open("rb") as stream:
                stream.seek(self.offsets.get(path, 0))
                while line := stream.readline():
                    if not line.endswith(b"\n"):
                        break
                    self.rows.append(json.loads(line))
                    self.offsets[path] = stream.tell()
        latest = max((row["step"] for row in self.rows if row["event"] == "step"), default=0)
        first = latest - self.window_steps + 1
        recent = [row for row in self.rows if row["event"] == "step" and row["step"] >= first]
        cutoff = min((row["wall_ns"] - (row["end"] - row["start"]) for row in recent), default=0)
        requests = {row["request"] for row in self.rows if "request" in row}
        ordered = sorted(requests, key=lambda key: tuple(map(int, key.rsplit(":", 2)[-2:])))
        done = {row["request"] for row in self.rows
                if row["event"] == "commit" and row["rank"] == 0}
        keep = set(ordered[-self.window_steps:]) | (requests - done)
        self.rows = list(chain(recent, (
            row for row in self.rows
            if row["event"] in {"started", "load"}
            or row.get("request") in keep
            or (row["event"] == "finalize" and "request" not in row and row["wall_ns"] >= cutoff)
        )))
        return sorted(self.rows, key=lambda row: row["wall_ns"])


class BridgeControl:
    """Synchronize acknowledged decisions on a fresh, bounded Gloo group per launch."""

    def __init__(self, config: ControlConfig, profile_dir: Path):
        self.config = config
        self.directory = profile_dir
        self.controller = None
        self.decided_ns = None
        self.inputs = None
        self.attempt = generation()
        self.group = None
        self.issued = {}
        self.risk_source = None

    @classmethod
    def from_environment(cls):
        path = os.environ.get(CONFIG_ENV)
        if not path:
            return None
        directory = os.environ.get("FTCCL_DYNAMIC_PROFILE_DIR")
        if not directory:
            raise ValueError(f"{CONFIG_ENV} requires FTCCL_DYNAMIC_PROFILE_DIR on shared storage")
        return cls(ControlConfig.read(Path(path)), Path(directory))

    def _record(self, event, step, **fields):
        row = {"event": event, "step": step, "generation": self.attempt, "rank": self.rank,
               "host": socket.gethostname(), "wall_ns": time.time_ns(), **fields}
        try:
            with self.log.open("a", encoding="utf-8") as output:
                output.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        except OSError:
            _LOG.exception("Unable to write Dynamic_Checkpoint controller event %s", event)

    def _barrier(self):
        if self.group is not None:
            self.dist.monitored_barrier(group=self.group, timeout=self.timeout)

    def _broadcast(self, step, packet):
        if self.group is not None:
            boxed = [packet]
            self.dist.broadcast_object_list(boxed, src=self.config.coordinator_rank, group=self.group)
            packet = boxed[0]
        if packet["generation"] != self.attempt or packet["step"] != step:
            raise RuntimeError("Controller ranks disagree on their generation or completed step")
        return packet

    def _restore(self, checkpoint, step):
        if not checkpoint.load or not step:
            return None, "initial"
        path = Path(checkpoint.load)
        expected = f"iter_{step:07d}"
        if path.name != expected:
            path /= expected
        try:
            snapshot = json.loads((path / PLAN_FILE).read_text())
            if snapshot["world_size"] != self.world:
                return None, "checkpoint_world_size_mismatch"
            decided, inputs = snapshot["decided_ns"], snapshot["inputs"]
            if ((decided is not None and (type(decided) is not int or decided <= 0))
                    or (inputs is not None and not isinstance(inputs, dict))):
                return None, "invalid_checkpoint_plan"
            Controller(self.config, initial_interval=checkpoint.save_interval,
                       start_step=step, snapshot=snapshot)
        except FileNotFoundError:
            return None, "no_checkpoint_plan"
        except (OSError, ValueError, TypeError, KeyError):
            return None, "invalid_checkpoint_plan"
        return snapshot, "restored"

    def start(self, state):
        from torch import distributed as dist

        checkpoint = state.cfg.checkpoint
        if not checkpoint.save or checkpoint.non_persistent_save_interval:
            raise ValueError("Dynamic control requires persistent checkpoint saves")
        step = state.train_state.step
        self.dist = dist
        self.rank = dist.get_rank()
        self.world = dist.get_world_size()
        self.timeout = timedelta(seconds=self.config.coordination_timeout_seconds)
        if not self.config.coordinator_rank < self.world:
            raise ValueError("Controller coordinator is outside this worker group")
        run = os.environ.get("TORCHELASTIC_RUN_ID")
        if not run:
            raise ValueError("Dynamic control requires the torchrun run identity")
        self.reader = ProfileWindow(self.directory, run, self.attempt, window_steps=self.config.window_steps)
        log_dir = self.directory / "controller"
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log = log_dir / f"{self.reader.prefix}r{self.rank}.jsonl"
        self.controller = Controller(self.config, initial_interval=checkpoint.save_interval, start_step=step)
        if self.world > 1:
            self.group = dist.new_group(backend="gloo", timeout=self.timeout)
        try:
            snapshot, reason = None, None
            if self.rank == self.config.coordinator_rank:
                snapshot, reason = self._restore(checkpoint, step)
            initial = asdict(self.controller.plan)
            packet = self._broadcast(step, {
                "generation": self.attempt, "step": step, "initial": initial,
                "snapshot": snapshot, "reason": reason, "config": asdict(self.config),
            })
            if packet["initial"] != initial or packet["config"] != asdict(self.config):
                raise ValueError("Controller configuration or initial interval differs across ranks")
            self.controller = Controller(self.config, initial_interval=checkpoint.save_interval, start_step=step,
                                         snapshot=packet["snapshot"])
            if packet["snapshot"] is not None:
                self.decided_ns = packet["snapshot"]["decided_ns"]
                self.inputs = packet["snapshot"]["inputs"]
            self._barrier()
        except Exception:
            self._record("control_sync_failed", step, boundary="start")
            raise
        if self.rank == self.config.coordinator_rank and self.config.cluster_manager is not None:
            recovery_root = os.environ.get(CONTROL_ENV)

            def record_restore(history):
                record_confirmed_restore(history, Path(recovery_root) if recovery_root else None, self.directory,
                                         run, self.attempt, loaded_step=step, world=self.world)

            self.risk_source = RuntimeClusterRisk(
                self.config.cluster_manager, history_run_id(run), self.attempt,
                max_age_seconds=self.config.max_risk_age_seconds,
                on_restore=record_restore if recovery_root and self.attempt else None,
            )
        self._record("start", step, plan=asdict(self.controller.plan), durable_step=self.controller.durable_step,
                     reason=packet["reason"], world=self.world)

    def _evaluate(self, step, now_ns):
        config, ctl = self.config, self.controller
        inputs = {}
        try:
            risk = read_risk(config, now_ns)
        except (OSError, ValueError, TypeError):
            risk = None
        if risk is None and self.risk_source is None:
            return ctl.hold("invalid_risk"), inputs
        try:
            events = self.reader.read()
            if self.risk_source is not None:
                hosts = {row["rank"]: row["host"] for row in events}
                hosts.update({row["rank"]: row["risk_node"] for row in events if row.get("risk_node")})
                # Use the same current-generation rank layout as the cost model.
                if hosts.keys() == set(range(self.world)):
                    risk, detail = self.risk_source.poll(risk, tuple(sorted(set(hosts.values()))), now_ns)
                    inputs["risk_selection"] = detail
                else:
                    inputs["risk_selection"] = {"reason": "unknown_training_nodes"}
            if risk is None:
                return ctl.hold("invalid_risk"), inputs
            inputs["risk"] = asdict(risk)
            summary = summarize(events, window=config.window_steps)
            job = summary["job"]
            for key, count in (("tau", config.min_step_samples), ("I", config.min_step_samples),
                               ("T_foreground", config.min_checkpoint_samples), ("W", config.min_checkpoint_samples)):
                metric = job.get(key, {})
                if not metric.get("valid") or metric["samples"] < count:
                    return ctl.hold(f"insufficient_{key}"), inputs
                if abs(now_ns - metric["updated_ns"]) > config.max_profile_age_seconds * 1e9:
                    return ctl.hold(f"stale_{key}"), inputs
            model = inputs_from_profile(events, window=config.window_steps)
            if model.current_step != step or model.durable_step != ctl.durable_step:
                return ctl.hold("profile_progress_mismatch"), inputs
            if any(node.updated_ns is None or
                   abs(now_ns - node.updated_ns) > config.max_profile_age_seconds * 1e9
                   for node in model.memory.values()):
                return ctl.hold("stale_node_memory"), inputs
            inputs.update(
                profiler={key: job[key] for key in ("tau", "I", "D", "B", "Q", "W", "S", "M", "inflight", "C")},
                nodes={name: {"budget_bytes": node.budget_bytes, "updated_ns": node.updated_ns}
                       for name, node in model.memory.items()},
                current_step=step, durable_step=model.durable_step,
                unprotected_steps=step - model.durable_step,
                pending=[save.step for save in model.pending], window_steps=config.window_steps,
            )
            outcome = solve(model, risk, config.f_min, config.f_max, horizon_steps=config.horizon_steps)
            inputs["cost_status"] = outcome.status
            inputs["cost_reason"] = outcome.reason
            inputs["rejected_for"] = sorted({reason for row in outcome.candidates for reason in row.reason})
            decision = ctl.propose(step, risk.rate, outcome)
            chosen = next((row for row in outcome.candidates if row.f == outcome.f_optimal), None)
            if chosen is not None:
                inputs["candidate"] = {"interval_steps": chosen.f, "seconds_per_step": chosen.J,
                                       "new_memory_bytes": dict(chosen.memory), "pending_peak": chosen.pending_peak}
            return decision, inputs
        except (OSError, ValueError, KeyError, TypeError) as error:
            _LOG.info("Controller at step %s retained its plan: %s", step, error)
            return ctl.hold("unavailable_profile_or_cost"), inputs
        except Exception:
            _LOG.exception("Controller calculation failed at step %s", step)
            return ctl.hold("calculation_failed"), inputs

    def boundary(self, step):
        ctl = self.controller
        if step % self.config.evaluate_every_steps:
            return
        start = time.monotonic_ns()
        try:
            self._barrier()
            packet = None
            if self.rank == self.config.coordinator_rank:
                now = time.time_ns()
                decision, inputs = self._evaluate(step, now)
                packet = {"generation": self.attempt, "step": step, "decided_ns": now, "inputs": inputs,
                          "previous": asdict(ctl.plan), "decision": asdict(decision),
                          "retained_profile_events": len(self.reader.rows)}
            packet = self._broadcast(step, packet)
            old, decision = packet["previous"], packet["decision"]
            if old != asdict(ctl.plan):
                raise RuntimeError("Controller ranks disagree on the preceding plan")
            plan = Plan(**decision["plan"])
            self._barrier()
            ctl.apply(plan)
        except Exception:
            self._record("control_sync_failed", step, boundary="decision")
            raise
        if decision["plan"] != old:
            self.decided_ns, self.inputs = packet["decided_ns"], packet["inputs"]
        self._record("decision", step, previous=old, plan=asdict(plan), reason=decision["reason"],
                     candidate_interval=decision["candidate_interval"], cost=decision["cost"],
                     inputs=packet["inputs"], decided_ns=packet["decided_ns"],
                     retained_profile_events=packet["retained_profile_events"],
                     sync_and_evaluation_ns=time.monotonic_ns() - start)

    def trigger(self, step):
        issued = self.controller.trigger(step)
        self.issued[step] = (issued, self.decided_ns, self.inputs)
        self._record("trigger", step, plan=asdict(issued), pending=sorted(self.controller.pending))

    def publish(self, step, path):
        issued, decided, inputs = self.issued.pop(step)
        snapshot = self.controller.commit(issued, decided_ns=decided, inputs=inputs)
        snapshot.update(world_size=self.world, generation=self.attempt)
        if self.rank == 0:
            write_record(path / PLAN_FILE, snapshot)
        self._record("commit", step, plan=snapshot["plan"], durable_step=self.controller.durable_step,
                     pending=sorted(self.controller.pending))


@contextmanager
def bridge_hooks(control):
    """Use Bridge's native save branch for the explicitly admitted steps."""
    if control is None:
        yield
        return

    training = import_module("megatron.bridge.training.train")
    pretrain = import_module("megatron.bridge.training.pretrain")
    native_train = training.train
    native_pretrain_train = pretrain.train
    native_decide = training.checkpoint_and_decide_exit
    native_save = training.save_checkpoint_and_time
    train_args = inspect.signature(native_train)

    @wraps(native_train)
    def run(*args, **kwargs):
        state = train_args.bind(*args, **kwargs).arguments["global_state"]
        control.start(state)
        return native_train(*args, **kwargs)

    @wraps(native_decide)
    def decide(state, *args, **kwargs):
        step = state.train_state.step
        control.boundary(step)
        checkpoint = state.cfg.checkpoint
        initial = checkpoint.save_interval
        # The absolute plan is authoritative. This value is only the Boolean
        # admission shim for Bridge's existing regular branch during this call.
        due = control.controller.due(step) or step == state.cfg.train.train_iters
        checkpoint.save_interval = step if due else 0
        try:
            return native_decide(state, *args, **kwargs)
        finally:
            checkpoint.save_interval = initial

    @wraps(native_save)
    def save(state, *args, **kwargs):
        step = state.train_state.step
        if step <= control.controller.plan.last_trigger:
            return None
        control.trigger(step)
        return native_save(state, *args, **kwargs)

    training.train = pretrain.train = run
    training.checkpoint_and_decide_exit = decide
    training.save_checkpoint_and_time = save
    try:
        yield
    finally:
        training.train = native_train
        pretrain.train = native_pretrain_train
        training.checkpoint_and_decide_exit = native_decide
        training.save_checkpoint_and_time = native_save
