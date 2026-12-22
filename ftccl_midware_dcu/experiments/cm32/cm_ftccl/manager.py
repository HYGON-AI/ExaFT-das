# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Cluster Manager owns the allocation, state transitions and replacement decision."""
from pathlib import Path

from cluster_manager.config import global_config
from cluster_manager.controller.distributed_job_manager import DistributedJobManager
from cluster_manager.event.event_bus import Event, EventType
from cluster_manager.monitor.nhc_monitor import NodePoolProxy
from cluster_manager.node_management.node_blacklist_manager import BlacklistManager, FaultType
from cluster_manager.node_management.node_pool import NodePool
from cluster_manager.runtime.job_state_machine import JobCommand, JobStateMachine, Signal
from cluster_manager.runtime.run_state_manager import RunState
from cluster_manager.runtime.runtime_context import RuntimeContext
from ftccl_megatron_patch.recovery_strategies.Warm_Standby.protocol import read, record


class WarmStateMachine(JobStateMachine):
    """Only this launch mode can replace a lost host before the ordinary STOP path."""
    pending = None
    generation = 0

    def _event_to_signal(self, event):
        if event.type == EventType.PLATFORM and event.payload.get("type") == "node_down":
            return Signal.NODE_ABNORMAL
        return super()._event_to_signal(event)

    def _handle_node_abnormal(self, payload):
        if (self.ctx.run_state != RunState.RUNNING or self.pending or self.generation
                or payload.get("job") != self.ctx.runtime_args["job_id"]
                or payload.get("generation") != self.generation
                or payload.get("type") != "node_down"
                or payload.get("abnormal_nodes") != [self.ctx.protected]):
            return JobCommand.NONE
        self.pending = payload.copy()
        self.ctx.recovery_phase = "handoff"
        self._set_state(RunState.RECOVERING)
        return JobCommand.REPLACE_NODE

    def acknowledge(self, receipt):
        if (not self.pending or self.ctx.run_state != RunState.RECOVERING
                or receipt["job"] != self.pending["job"] or receipt["generation"] != 1
                or receipt["step"] <= self.pending["step"]
                or receipt["world"] != self.ctx.world):
            raise RuntimeError("Invalid recovery acknowledgement")
        self.generation = 1
        self.pending = None
        self.ctx.recovery_phase = None
        self._set_state(RunState.RUNNING)


class WarmJobManager(DistributedJobManager):
    """Use the native run loop, command dispatcher, EventBus and persisted RuntimeContext."""

    def _ensure_slurm_job(self):
        # This mode may only operate on an existing allocation, never submit a new parent.
        from allocation import Allocation
        self.allocation = Allocation(self.slurm_mgr, self.job_id, self.job_name)
        self.allocation.verify_initial()
        self.mode = self.allocation.mode

    def _init_components(self):
        self.root = Path(self.workspace_dir).resolve().parent
        self.log = self.root / "controller.jsonl"
        if self.cluster_schedule != "SLURM" or self.root != self.allocation.root:
            raise ValueError("Invalid controller workspace")
        if self.log.exists() or (self.root / "train").exists() or (self.root / "workspace/running_state.json").exists():
            raise FileExistsError("A fresh controller workspace is required")
        for path in (global_config.BLACKLIST_PERSISTENCE_PATH, global_config.BLACKLIST_PERSISTENCE_BACKUP_PATH):
            if Path(path).resolve().parent != self.root or Path(path).exists():
                raise ValueError("The experiment requires its own fresh blacklist")
        self.nodes = self.runtime_args["required_nodes_num"]
        self.slots = self.runtime_args["slots_per_node"]
        self.hosts = self.allocation.hosts
        if len(self.hosts) != self.nodes or len(set(self.hosts)) != self.nodes:
            raise ValueError("Allocation size does not match the requested training layout")
        self.pool = NodePool(self.workspace_dir, self.hostfile)
        # The scoped allocation monitor below replaces the generic host-wide probe.
        proxy = NodePoolProxy(self.pool, self.event_bus, self.slurm_mgr)
        self.ctx = RuntimeContext(self.runtime_args, proxy)
        self.ctx.protected = self.allocation.protected
        self.ctx.world = self.nodes * self.slots
        self.state_machine = WarmStateMachine(self.ctx)
        self.running = True
        self.note("MANAGER_INIT", hosts=self.hosts, protected=self.ctx.protected)

    def note(self, event, **data):
        record(self.log, event, job=self.job_id, state=self.ctx.run_state.name, **data)

    def _start_training(self):
        self.pool.apply_node_list_resources(self.hosts, self.slots)
        if self.pool.running_nodes != self.hosts or len(self.pool.backup_nodes) != int(self.mode != "healthy"):
            raise RuntimeError("Expected one eligible standby and the original training hosts")
        self.spare = "unassigned"
        if self.mode != "healthy":
            self.spare, = self.pool.backup_nodes
            self.note("STANDBY_SELECTED", spare=self.spare, mode=self.mode)
        if self.mode == "warm":
            self.allocation.reserve(self.spare)
        self.launcher.start(self.runtime_args, self.hosts, self.ctx.protected, self.spare, self.root, self.mode)
        self.note("WORKERS_READY", spare=self.spare)
        return self.state_machine.on_train_success("start")

    def _next_command(self):
        if self.ctx.run_state == RunState.PENDING and self.launcher.training_started():
            self.event_bus.publish(Event(EventType.LOG_MONITOR, {"type": "normal"}))
        if self.ctx.run_state == RunState.RUNNING and not self.state_machine.generation:
            if self.mode == "healthy":
                self._finish_training()
                return JobCommand.NONE
            self.allocation.arm()
            lost = self.allocation.lost_host()
            if lost:
                payload = dict(type="node_down", job=self.job_id, generation=0,
                               abnormal_nodes=[lost], step=self.allocation.failure_step)
                self.note("NODE_DOWN", host=lost, source="private-allocation")
                self.event_bus.publish(Event(EventType.PLATFORM, payload))
            else:
                self.launcher.check_workers(self.launcher.targets)
        return super()._next_command()

    def _execute(self, cmd):
        self.note("COMMAND", command=cmd.name)
        if cmd == JobCommand.START_TRAINING:
            return super()._execute(cmd)
        if cmd != JobCommand.REPLACE_NODE or not self.state_machine.pending:
            raise RuntimeError("Refusing generic stop or restart in the private FTCCL run")
        fault = self.state_machine.pending
        failed, = fault["abnormal_nodes"]
        source = read(self.launcher.root / "committed.json")
        if (source["job"] != self.job_id or source["world"] != self.ctx.world
                or source["generation"] != 0 or not 0 < source["step"] <= fault["step"]):
            raise RuntimeError("Invalid durable checkpoint")
        self.launcher.check_workers(self.launcher.targets)
        result = self.pool.add_abnormal_nodes([failed])
        if result != (True, True, [failed], [failed]):
            raise RuntimeError(f"Node pool rejected the failure: {result}")
        BlacklistManager.get_instance().report_fault(
            failed, FaultType.MANUAL, description="Isolated FTCCL node-down injection")
        self.pool.apply_node_num_resources(self.nodes, self.slots)
        replacement = [self.spare if h == failed else h for h in self.hosts]
        if self.pool.running_nodes != replacement or self.pool.abnormal_nodes != [failed]:
            raise RuntimeError("Replacement differs from the READY worker mapping")
        self.note("REPLACEMENT", old=failed, new=self.spare, ranks=self.launcher.targets,
                  source_step=source["step"], fault_type="MANUAL")
        if self.mode == "cold":
            self.allocation.reserve(self.spare)
        self.allocation.transfer(failed, self.spare, replacement)
        self.note("FTCCL_REQUEST", new=self.spare, generation=1)
        plan = self.launcher.recover(self.job_id, failed, self.spare, source)
        self.note("PLAN_EXECUTED", activate=plan["activate_ranks"], launch=plan["launch_ranks"], rejoin=plan["rejoin_ranks"])
        receipt = self.launcher.wait_for_progress(source, fault["step"])
        self.state_machine.acknowledge(receipt)
        self.note("RECOVERY_ACK", receipt=receipt)
        self._finish_training()
        return JobCommand.NONE

    def _finish_training(self):
        self.launcher.finish()
        self.ctx.set_state(RunState.COMPLETE)
        self.note("COMPLETED")
        self.running = False

    def run(self):
        try:
            super().run()
        except BaseException as exc:
            if self.ctx is not None:
                self.ctx.set_state(RunState.FAULT)
                self.note("FAILED", reason=str(exc))
            raise
        finally:
            try:
                self.launcher.stop()
            finally:
                if hasattr(self, "pool"):
                    BlacklistManager.get_instance().stop()
