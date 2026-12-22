# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Transport for the CM launcher's single isolated host-replacement experiment."""
import json
import socket
import time
from inner import (A, B, C, TRAIN, HEALTHY, root, env, cmd, field, log, require_job,
                   node_info, verify_controller, wait_until)


class Allocation:
    def __init__(self, slurm, job, name):
        self.slurm, self.job, self.name = slurm, job, name
        self.hosts, self.protected, self.root = TRAIN, B, root
        self.mode = env["WS_CASE"]
        self.failure_step = int(env["WS_INJECT_STEP"])
        self.donor = None
        self.armed = False
        self.deadline = time.monotonic() + 3000

    def members(self):
        ok, nodes = self.slurm.get_job_nodes(verbose=False)
        if not ok:
            raise RuntimeError("Failed membership query is not evidence of a fault")
        return set(nodes)

    def check(self, hosts):
        snapshot = require_job(self.job, self.name, hosts)
        if (self.members() != set(hosts) or field(snapshot, "StartTime") != self.start
                or field(snapshot, "Restarts") != "0"):
            raise RuntimeError("Original job identity or membership changed")
        log("allocation-cm.jsonl", "ALLOCATION", job=self.job, hosts=hosts)

    def verify_initial(self):
        verify_controller()
        if (self.job != env["NK_FIRST"] or self.job != env["SLURM_JOB_ID"]
                or self.name != "ftccl-cm32" or socket.gethostname().split(".")[0] != A):
            raise RuntimeError("Wrong training allocation")
        self.start = field(require_job(self.job, self.name, TRAIN), "StartTime")
        self.check(TRAIN)

    def reserve(self, spare):
        if self.donor or spare != C:
            raise RuntimeError("Invalid standby host")
        self.hold = "ws-expand-" + self.job
        cmd("salloc", "--no-shell", "--immediate=15", "--no-kill", "--time=01:25:00",
            "--partition=validation", "--job-name=" + self.hold, "--dependency=expand:" + self.job,
            "-N1", "-n1", "-c112", "-w", spare, "--gres=gpu:Hygon:8", "--mem=400G", timeout=25)
        donor, = cmd("squeue", "-h", "-n", self.hold, "-o", "%i").split()
        if not donor.isdecimal() or donor in (self.job, env["NK_OUTER"]):
            raise RuntimeError("Invalid expansion job")
        require_job(donor, self.hold, [C])
        self.donor = env["WS_DONOR"] = donor
        # Create the inode on the reader before any remote writer starts. Poll
        # file contents, not a cached negative lookup of a remote rename.
        if self.mode == "warm":
            self.receipt = root / "attach.json"
            self.receipt.touch(exist_ok=False)
        log("allocation-cm.jsonl", "RESERVED", donor=donor, job=self.job, spare=spare)

    def arm(self):
        if not self.armed:
            (root / "armed").write_text(self.job + "\n")
            self.armed = True

    def lost_host(self):
        if time.monotonic() >= self.deadline:
            raise TimeoutError("No confirmed node event")
        hosts = self.members()
        if hosts == set(TRAIN):
            return None
        info = node_info(B)
        if (hosts != set(TRAIN) - {B} or "DOWN" not in field(info, "State")
                or "WS_EXPERIMENT_" + root.name not in info):
            raise RuntimeError("Unconfirmed or unexpected node loss")
        self.check(HEALTHY)
        return B

    def transfer(self, failed, spare, replacement):
        if failed != B or spare != C or replacement != HEALTHY + [C]:
            raise RuntimeError("Refusing unassigned replacement")
        wait_until(lambda: (root/"fenced.json").read_bytes(), 110, "old container not fenced")
        run = root / "train"
        if self.mode == "warm":
            wait_until(lambda: (run/"prewarm-step.done").exists(), 20, "standby Step")
        verify_controller()
        self.check(HEALTHY)
        require_job(self.donor, self.hold, [C])
        cmd("scontrol", "update", "JobId=" + self.donor, "NumNodes=0")
        self.check(replacement)
        if self.mode == "cold":
            log("allocation-cm.jsonl", "TRANSFER", donor=self.donor, job=self.job, spare=spare)
            return
        (run/"transfer.done").write_text(self.job + "\n")
        wait_until(lambda: self.receipt.read_bytes().endswith(b"\n"), 50, "standby attach")
        attached = json.loads(self.receipt.read_text())
        if (attached["job"] != self.job or attached["host"] != spare
                or not attached["step"].isdecimal()):
            raise RuntimeError("Wrong attach receipt")
        log("allocation-cm.jsonl", "TRANSFER", donor=self.donor, job=self.job, attach=attached)
