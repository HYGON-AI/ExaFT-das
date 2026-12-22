# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""FTCCL executes only a replacement authorized by Cluster Manager."""
from dataclasses import asdict
import json
from pathlib import Path
from threading import Thread
import time

from run_megatron_bridge_warm_standby import parse_args
from ftccl_megatron_patch.recovery_strategies.Warm_Standby.protocol import (
    ControlServer, publish, read, record,
)
from ftccl_megatron_patch.recovery_strategies.Warm_Standby.runtime import Supervisor
from ftccl_megatron_patch.recovery_strategies.Warm_Standby.strategy import NodeFault


class WarmLauncher:
    def __init__(self):
        self.supervisor = self.server = None

    def start(self, options, hosts, protected, spare, root, mode):
        slots = options["slots_per_node"]
        workers = [(node, i) for node in hosts for i in range(slots)]
        self.targets = tuple(r for r, (host, _) in enumerate(workers) if host == protected)
        if not self.targets or 0 in self.targets or spare in hosts:
            raise ValueError("Unsupported standby mapping")
        self.root = root / "train"
        self.spare = spare
        argv = ["--job-id", options["job_id"], "--prepare-script", options["exec_path"],
                "--run-dir", str(self.root), "--lease-dir", str(root / "leases")]
        for host, device in workers:
            argv.extend(["--worker", f"{host}:{device}"])
        for rank in self.targets:
            argv.extend(["--standby", f"{rank}@{spare}:{workers[rank][1]}"])
        if mode != "warm":
            argv.append("--cold-start")
        args = parse_args(argv + options["ftccl_args"])
        if (args.cold_start != (mode != "warm") or args.node_dir or args.worker_dir or args.workers != workers
                or args.job_id != options["job_id"] or args.run_dir != self.root
                or args.prepare_script != str(Path(options["exec_path"]).resolve())
                or args.lease_dir != root / "leases"
                or args.spares != {r: (spare, workers[r][1]) for r in self.targets}):
            raise ValueError("FTCCL must respect the manager's job and worker layout")
        self.root.mkdir()
        self.root.chmod(0o2700)
        (self.root / "checkpoints").mkdir()
        (self.root / "checkpoints").chmod(0o2770)
        self.server = ControlServer(args.control_addr)
        Thread(target=self.server.serve_forever, daemon=True).start()
        self.supervisor = Supervisor(args, self.server)
        self.supervisor.start()
        self.deadline = time.monotonic() + args.ready_timeout

    def training_started(self):
        if time.monotonic() > self.deadline:
            raise TimeoutError("No valid training update")
        self.check_workers()
        return any(e["event"] == "update" and not e["skipped"]
                   for e in events(self.root / "g0-r0/audit.jsonl"))

    def check_workers(self, exclude=()):
        for rank, worker in self.supervisor.active.items():
            if rank not in exclude and worker.exit_status() is not None:
                raise RuntimeError(f"Unexpected training exit on rank {rank}")
        for worker in self.supervisor.spares.values():
            worker.ready()

    def recover(self, job, failed, spare, source):
        sup = self.supervisor
        if (job != sup.args.job_id or self.spare != spare
                or any(sup.args.workers[r][0] != failed for r in self.targets)
                or read(self.root / "committed.json") != source):
            raise RuntimeError("Worker layout or checkpoint changed during handoff")
        fault = NodeFault(job, 0, failed, self.targets, "DOWN")
        record(sup.log, "FAULT", source="cluster-manager", **asdict(fault))
        publish(self.root / "fault.0.json", asdict(fault), once=True)
        sup.recover(fault)
        plan = read(self.root / "plan.json")
        # RecoveryPlan.to_dict omits empty optional rank lists on cold start.
        plan.setdefault("activate_ranks", [])
        if (read(self.root / "restore.json") != source or plan["generation"] != 1
                or plan["source_iteration"] != source["step"]
                or plan["activate_ranks"] != ([] if sup.args.cold_start else list(self.targets))
                or plan["rejoin_ranks"] != [r for r in range(source["world"]) if r not in self.targets]
                or plan["launch_ranks"] != (list(self.targets) if sup.args.cold_start else []) or plan["restart_ranks"]):
            raise RuntimeError("Unexpected recovery plan")
        return plan

    def wait_for_progress(self, source, before_fault):
        deadline = time.monotonic() + self.supervisor.args.activation_timeout
        while time.monotonic() < deadline:
            commit = read(self.root / "committed.json")
            if commit != source:
                if (commit["job"] != source["job"] or commit["generation"] != 1
                        or commit["world"] != source["world"] or commit["samples"] <= source["samples"]):
                    raise RuntimeError("Invalid new commit")
                if commit["step"] > before_fault:
                    for rank in range(commit["world"]):
                        prior = self.root / f"g0-r{rank}"
                        current = self.root / (f"g1-r{rank}" if rank in self.targets else f"rejoin1-r{rank}")
                        mismatch = check_rank(prior, current, source, before_fault, commit)
                        if mismatch:
                            record(self.root / "replay-differences.jsonl","LOSS_MISMATCH",rank=rank,**mismatch)
                    return commit
            self.check_workers()
            time.sleep(0.25)
        raise TimeoutError("Missing post-fault progress or global commit")

    def finish(self):
        if self.supervisor.monitor():
            raise RuntimeError("Second fault in the replacement generation")
        record(self.supervisor.log, "COMPLETED")

    def stop(self):
        # Only this supervisor owns these launcher processes. Never stop unrelated Python jobs.
        try:
            if self.supervisor:
                self.supervisor.close()
        finally:
            if self.server:
                self.server.shutdown()
                self.server.server_close()


def events(path):
    if path.is_file():
        with path.open() as stream:
            for line in stream:
                if line.endswith("\n"):
                    yield json.loads(line)


def check_rank(prior, current, source, before_fault, commit):
    old = list(events(prior / "audit.jsonl"))
    # Workers are still appending later steps. Only read the committed prefix.
    new = []
    for row in events(current / "audit.jsonl"):
        new.append(row)
        if row["event"] == "update" and row["step"] == commit["step"] and not row["skipped"]:
            break
    saved, = [e for e in old if e["event"] == "save" and e["step"] == source["step"]]
    loaded, = [e for e in new if e["event"] == "load"]
    if (loaded["step"] != source["step"] or loaded["samples"] != source["samples"]
            or any(saved[k] != loaded[k] for k in ("samples", "model", "optimizer", "rng", "scheduler"))):
        raise RuntimeError(f"Checkpoint mismatch on {current.name}")
    updates = {e["step"]: e for e in new if e["event"] == "update" and not e["skipped"]}
    for step in range(source["step"] + 1, commit["step"] + 1):
        if step not in updates:
            raise RuntimeError(f"Missing update {step} on {current.name}")
    if updates[commit["step"]]["samples"] != commit["samples"]:
        raise RuntimeError(f"Progress mismatch on {current.name}")
    for row in old:
        if row["event"] == "update" and source["step"] < row["step"] <= before_fault:
            if updates[row["step"]]["loss"] != row["loss"]:
                return dict(step=row["step"], before=row["loss"], replay=updates[row["step"]]["loss"])
