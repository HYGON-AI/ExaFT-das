"""Bridge checkpoint publication and worker-group recovery through torchrun."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import signal
import socket
from threading import Thread
import time


CONTROL_ENV = "EXAFT_DYNAMIC_RECOVERY_DIR"
CONFIG_ENV = "EXAFT_DYNAMIC_CONTROL_CONFIG"
PLAN_FILE = "exaft_save_plan.json"
_LEGACY_PLAN_FILE = "ftccl_save_plan.json"
_RESTART_TIMEOUT = 180
_LOG = logging.getLogger(__name__)


def write_record(path: Path, event: dict) -> None:
    temporary = path.with_suffix(f".{socket.gethostname()}.{os.getpid()}.tmp")
    with temporary.open("w") as output:
        json.dump(event, output)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def generation() -> int:
    return int(os.environ.get("TORCHELASTIC_RESTART_COUNT", "0"))


def restore_overrides(root: Path) -> list[str]:
    restart = generation()
    if restart == 0:
        return []
    record = json.loads((root / f"restart.{restart}.json").read_text())
    if record["world_size"] != int(os.environ["WORLD_SIZE"]):
        raise RuntimeError("Dynamic_Checkpoint restart changed the world size")
    return [f"checkpoint.load={record['directory']}", "checkpoint.ckpt_step=null"]


def record_confirmed_restore(history, root, profile_dir, run, attempt, *, loaded_step, world):
    """Pair an acknowledged native load with the previous attempt's real receipts."""
    from .profiler import previous_completed_step
    from .risk_model import history_run_id

    if root is None or attempt <= 0:
        return
    try:
        restart = json.loads((root / f"restart.{attempt}.json").read_text())
        if restart["step"] != loaded_step or restart["world_size"] != world:
            return
        previous = attempt - 1
        risk_run = history_run_id(run)
        for name in restart["faults"]:
            if Path(name).name != name or not name.startswith(f"fault.{previous}."):
                raise ValueError("Restart references an invalid fault receipt")
            event = json.loads((root / name).read_text())
            history.record_failure(risk_run, previous, event.get("risk_node", event["host"]),
                                   event["wall_ns"], receipt=event)
        completed = previous_completed_step(profile_dir, run, previous, world)
        history.record_restore(risk_run, previous, loaded_step=loaded_step, previous_step=completed,
                               observed_ns=time.time_ns())
    except (OSError, ValueError, KeyError, TypeError) as error:
        _LOG.warning("Unable to persist observed Dynamic_Checkpoint recovery: %s", error)


def _open_risk_history():
    from .risk_model import ClusterRiskConfig, RiskHistory

    source = os.environ.get(CONFIG_ENV)
    if source is None:
        return None
    path = Path(source)
    try:
        data = json.loads(path.read_text()).get("cluster_manager")
        if data is not None:
            return RiskHistory(ClusterRiskConfig.read(data, path.parent))
    except (OSError, ValueError, TypeError, AttributeError) as error:
        _LOG.warning("Unable to open optional Dynamic_Checkpoint risk history: %s", error)
    return None


def read_checkpoint_plan(directory: Path) -> dict:
    try:
        text = (directory / PLAN_FILE).read_text()
    except FileNotFoundError:
        text = (directory / _LEGACY_PLAN_FILE).read_text()
    return json.loads(text)


def wait_for_checkpoint_files(directory: Path, *, dynamic: bool, timeout: float) -> None:
    """Refresh directory visibility and open the committed metadata on this host."""
    required = [".metadata", "metadata.json", "train_state.pt"]
    deadline = time.monotonic() + timeout
    while True:
        try:
            # Readdir refreshes lookups that cached an absent filename before NFS publication.
            with os.scandir(directory) as entries:
                names = {entry.name for entry in entries}
            plan_file = _LEGACY_PLAN_FILE if PLAN_FILE not in names and _LEGACY_PLAN_FILE in names else PLAN_FILE
            filenames = [*required, plan_file] if dynamic else required
            missing = set(filenames) - names
            if missing:
                raise FileNotFoundError(f"Directory entries not yet visible: {sorted(missing)}")
            for name in filenames:
                with (directory / name).open("rb") as source:
                    if not source.read(1):
                        raise EOFError(f"Empty committed checkpoint metadata: {name}")
            return
        except (FileNotFoundError, EOFError) as error:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Committed checkpoint {directory} is unreadable on {socket.gethostname()}") from error
            time.sleep(0.2)


def live_session_members(sessions: set[int]) -> dict[int, int]:
    members = {}
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        session = int(fields[3])
        if session in sessions and fields[0] not in {"Z", "X"}:
            members[int(stat.parent.name)] = session
    return members


def stop_remaining_workers(sessions: set[int]) -> list[int]:
    """Clean up children of workers that exited before torchrun sent its signal."""
    remaining = live_session_members(sessions)
    stopped = sorted(remaining)
    for sig, grace in ((signal.SIGTERM, 8), (signal.SIGKILL, 12)):
        if not remaining:
            break
        for group in set(remaining.values()):
            try:
                os.killpg(group, sig)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + grace
        while remaining and time.monotonic() < deadline:
            time.sleep(0.1)
            remaining = live_session_members(sessions)
    if remaining:
        raise RuntimeError(f"Dynamic_Checkpoint workers are still alive: {sorted(remaining)}")
    return stopped


def run_recovery_launcher(root: Path) -> None:
    from torch.distributed.elastic.agent.server.api import RunResult, WorkerState
    from torch.distributed.elastic.utils.store import barrier
    from torch.distributed.launcher import api as launcher
    from torch.distributed.run import main

    from .risk_model import history_node, history_run_id

    history = _open_risk_history()
    history_writers = []

    def persist_failure(run, attempt, record):
        try:
            history.record_failure(run, attempt, record["risk_node"], record["wall_ns"], receipt=record)
        except OSError as error:
            _LOG.warning("Unable to persist failed attempt in risk history: %s", error)

    class CheckpointAgent(launcher.LocalElasticAgent):
        def _generation(self, group):
            return group.spec.max_restarts - self._remaining_restarts

        def _event(self, group, name, attempt, **fields):
            record = {"event": name, "generation": attempt, "node_rank": group.group_rank,
                      "host": socket.gethostname(), "wall_ns": time.time_ns(), **fields}
            if name == "fault" and history is not None:
                record["risk_node"] = history_node(record["host"])
            write_record(root / f"{name}.{attempt}.{group.group_rank}.json", record)
            if name == "fault" and history is not None:
                try:
                    run = history_run_id(group.spec.rdzv_handler.get_run_id())
                    writer = Thread(target=persist_failure, args=(run, attempt, record), daemon=True)
                    writer.start()
                    history_writers.append(writer)
                except (AttributeError, RuntimeError) as error:
                    _LOG.warning("Unable to persist failed attempt in risk history: %s", error)
            return record

        def _monitor_workers(self, group):
            attempt = self._generation(group)
            if any(root.glob(f"fault.{attempt}.*.json")):
                return RunResult(state=WorkerState.UNHEALTHY)
            result = super()._monitor_workers(group)
            if result.state in (WorkerState.FAILED, WorkerState.UNHEALTHY):
                self._event(group, "fault", attempt, source="torchrun-worker-exit",
                            state=result.state.name, failed_ranks=sorted(result.failures),
                            exit_statuses={rank: failure.exitcode for rank, failure in result.failures.items()},
                            pids={rank: failure.pid for rank, failure in result.failures.items()})
            return result

        def _shutdown(self, *args, **kwargs):
            pids = set(self._pcontext.pids().values()) if self._pcontext else set()
            try:
                super()._shutdown(*args, **kwargs)
            finally:
                if pids:
                    self._orphan_pids = stop_remaining_workers(pids)

        def _restart_workers(self, group):
            attempt = self._generation(group)
            faults = sorted(root.glob(f"fault.{attempt - 1}.*.json"))
            if not faults:
                raise RuntimeError("Dynamic_Checkpoint restart has no recorded worker failure")
            old_workers = {w.global_rank: w.id for w in group.workers}
            self._stop_workers(group)
            self._event(group, "stopped", attempt - 1, worker_pids=old_workers,
                        orphan_pids=self._orphan_pids, remaining_pids=[])
            key = f"exaft-dynamic-restart/{attempt}"
            barrier(group.store, group.group_world_size, key + "/stopped", barrier_timeout=_RESTART_TIMEOUT)
            if group.group_rank == 0:
                committed = json.loads((root / "latest-committed.json").read_text())
                if committed["world_size"] != group.workers[0].world_size:
                    raise RuntimeError(f"Invalid committed Dynamic_Checkpoint: {committed}")
                committed["faults"] = [path.name for path in faults]
                write_record(root / f"restart.{attempt}.json", committed)
                group.store.set(key + "/source", json.dumps(committed))
            source = json.loads(group.store.get(key + "/source"))
            started = time.monotonic()
            wait_for_checkpoint_files(Path(source["directory"]), dynamic=bool(os.environ.get(CONFIG_ENV)),
                                      timeout=_RESTART_TIMEOUT)
            visibility = time.monotonic() - started
            barrier(group.store, group.group_world_size, key + "/visible", barrier_timeout=_RESTART_TIMEOUT)
            self._event(group, "restarting", attempt, source=source, checkpoint_visibility_seconds=visibility)
            group.state = WorkerState.STOPPED
            self._initialize_workers(group)

    # Reuse the installed torchrun argument parser, rendezvous, and worker launcher.
    original = launcher.LocalElasticAgent
    launcher.LocalElasticAgent = CheckpointAgent
    try:
        main()
    finally:
        launcher.LocalElasticAgent = original
        deadline = time.monotonic() + 0.25
        for writer in history_writers:
            writer.join(timeout=max(0, deadline - time.monotonic()))
