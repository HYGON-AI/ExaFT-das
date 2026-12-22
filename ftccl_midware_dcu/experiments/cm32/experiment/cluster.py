# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Isolate the inner controller and the node agents under the outer test job."""

from inner import TRAIN, ALL, cmd, verify_controller, require_job, log, node_info
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess as sp
import sys
import time


E = os.environ
ROOT = Path(E["NK_ROOT"])
KIT = Path(E["NK_KIT"])
PREFIX = Path(E["NK_INSTALL"])
A, B, C, CTL = (E["NK_" + key] for key in ("A", "B", "C", "CTL"))
HOST = socket.gethostname().split(".")[0]
LOCAL = Path("/tmp") / f"nk-{ROOT.parent.name}-{ROOT.name}"
PORT = int(E["NK_PORT"])
OUTER = f"{E['SLURM_JOB_ID']}.{E['SLURM_STEP_ID']}"
OUTER_DCUS = E.get("SLURM_STEP_GPUS", "")
DCUS = "0,1,2,3,4,5,6,7"
SELECT = "linear"
FIRST_JOB = int(E["NK_FIRST"])
NAME = "ftccl-cm32"
CONTAINER = f"ftccl-{ROOT.parent.name}-{ROOT.name}-{HOST}"


def stamp():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def say(message):
    sys.stdout.write(f"{stamp()} {message}\n")
    sys.stdout.flush()


def record(path, **data):
    path.write_text(json.dumps(dict(time=stamp(), epoch_ns=time.time_ns(), **data), indent=2) + "\n")


def marked(path):
    return bool(path.read_bytes())


def mark(path):
    path.write_text(stamp() + "\n")


def call(*args, timeout=5):
    try:
        p = sp.run(args, stdout=sp.PIPE, stderr=sp.STDOUT, text=True, errors="replace", timeout=timeout)
        return dict(rc=p.returncode, text=p.stdout.strip())
    except sp.TimeoutExpired:
        return dict(rc=124, text="timeout: " + " ".join(args))


def checked(*args, timeout=10):
    result = call(*args, timeout=timeout)
    if result["rc"]:
        raise RuntimeError(f"{' '.join(args)}: {result}")
    return result["text"]


def wait_until(test, timeout, description, interval=0.2):
    start = time.monotonic()
    while time.monotonic() - start < timeout and not marked(ROOT / "stop"):
        if test():
            return
        time.sleep(interval)
    raise RuntimeError(f"Timed out: {description}")


def state(text, key):
    match = re.search(rf"\b{key}=([^\s]+)", text)
    return match[1] if match else ""


def listener_is_free(ip, port):
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((ip, port))


def start(log, *args):
    with (ROOT / log).open("w") as stream:
        return sp.Popen(args, stdout=stream, stderr=sp.STDOUT)


def end(proc):
    if proc and proc.poll() is None:
        proc.send_signal(signal.SIGCONT)
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except sp.TimeoutExpired:
            proc.kill()
            proc.wait()


def get_ip():
    out = checked("ip", "-o", "-4", "addr", "show", "dev", E["FT_NET_IF"], "scope", "global")
    return re.search(r"\binet (\d+(?:\.\d+){3})/", out)[1]


def write_config(ip):
    nodes = [json.loads((ROOT / (n + ".json")).read_text()) for n in ALL]
    user = checked("id", "-un")
    (ROOT / "cgroup.conf").write_text("CgroupPlugin=disabled\n")
    (ROOT / "plugstack.conf").touch()
    (ROOT / "gres.conf").write_text("AutoDetect=off\n" + "".join(
        f"NodeName={n['host']} Name=gpu Type=Hygon File=/dev/dri/renderD[128-135] Flags=amd_gpu_env\n"
        for n in nodes
    ))
    conf = f"""ClusterName={E["NK_CLUSTER"]}
PluginDir={PREFIX}/lib/slurm
SlurmctldHost={CTL}({ip})
SlurmctldPort={PORT + 1}
SlurmdPort={PORT + 2}
SrunPortRange={PORT + 20}-{PORT + 248}
SlurmUser={user}
SlurmdUser={user}
SlurmctldPidFile={LOCAL}/slurmctld.pid
SlurmdPidFile={LOCAL}/slurmd.pid
StateSaveLocation={LOCAL}/state
SlurmdSpoolDir={LOCAL}/spool
AuthType=auth/munge
AuthInfo=socket={LOCAL}/munge.socket.2
CredType=cred/munge
ProctrackType=proctrack/linuxproc
TaskPlugin=task/none
SelectType=select/{SELECT}
SelectTypeParameters={"CR_Memory" if SELECT == "linear" else "CR_Core"}
SchedulerParameters=permit_job_expansion
JobAcctGatherType=jobacct_gather/none
AccountingStorageType=accounting_storage/none
JobCompType=jobcomp/filetxt
JobCompLoc={ROOT}/job-completions.log
PlugStackConfig={ROOT}/plugstack.conf
MpiDefault=none
JobRequeue=0
BatchStartTimeout=1800
SlurmdTimeout=90
MessageTimeout=15
KillWait=5
ReturnToService=0
MinJobAge=600
FirstJobId={FIRST_JOB}
GresTypes=gpu
SlurmctldDebug=debug
SlurmdDebug=info
DebugFlags=Steps,Gres
"""
    for n in nodes:
        hardware = n["hardware"]
        if SELECT == "linear":
            hardware = re.sub(r"\bRealMemory=\d+", "RealMemory=409600", hardware)
        conf += f"NodeName={n['host']} NodeAddr={n['ip']} {hardware} Gres=gpu:Hygon:8 State=UNKNOWN\n"
    sharing = " OverSubscribe=FORCE:2" if SELECT == "linear" else ""
    conf += f"PartitionName=validation Nodes={','.join(ALL)} Default=YES State=UP{sharing}\n"
    (ROOT / "slurm.conf").write_text(conf)


def start_munge():
    auth = str(LOCAL / "munge.socket.2")
    proc = start(f"{HOST}.munged.out", "munged", "--foreground", "--force", "--socket=" + auth,
                 "--key-file=" + str(ROOT / ".auth/munge.key"), "--pid-file=" + str(LOCAL / "munged.pid"),
                 "--seed-file=" + str(LOCAL / "munged.seed"), "--log-file=" + str(ROOT / f"{HOST}.munged.log"))
    wait_until(lambda: Path(auth).exists(), 15, f"private munge on {HOST}")
    return proc


def owned():
    ids = checked("docker", "ps", "-aq", "--no-trunc", "--filter", "label=ftccl.inner="+str(ROOT))
    if not ids:
        return None
    cid, = ids.split()
    info = call("docker", "inspect", "--format", "{{.Name}}", cid)
    if info["rc"] and "No such" in info["text"]:
        return None
    if info["rc"] or info["text"] != "/" + CONTAINER:
        raise RuntimeError("container name mismatch")
    return cid


def remove_container():
    cid = owned()
    if cid:
        log(HOST+".fence.jsonl","STOP_BEGIN", container=cid)
        result = call("docker", "stop", "--time", "3", cid, timeout=75)
        log(HOST+".fence.jsonl","STOP_END", container=cid, **result)
        deadline = time.monotonic() + 14
        while owned() == cid:
            state = call("docker","inspect","--format","{{.State.Status}} {{.HostConfig.AutoRemove}}",cid)
            if state["text"] == "exited false":
                checked("docker","rm",cid)
                break
            if time.monotonic() > deadline:
                raise RuntimeError(f"Container {cid} not released: {result} {state}")
            time.sleep(.25)
        log(HOST+".fence.jsonl","GONE", container=cid)
    assert owned() is None


def inject(boundary):
    meta = json.loads(boundary.read_text())
    assert HOST == B and (meta["step"],meta["committed"],meta["host"],meta["job"]) == (9,8,B,str(FIRST_JOB))
    verify_controller()
    before = require_job(str(FIRST_JOB), NAME, TRAIN)
    cid = owned()
    assert cid and checked("docker","inspect","--format","{{.State.Running}}",cid) == "true"
    args = ["scontrol","update",f"NodeName={B}","State=DOWN","Reason=WS_EXPERIMENT_"+ROOT.name]
    record(ROOT/"inject-start.json", host=HOST, boundary=meta, before=before, container=cid, command=args)
    result = cmd(*args)
    state_after = node_info(B)
    record(ROOT/"down.json", host=HOST, state=state_after, response=result)
    assert "DOWN" in state(state_after,"State")
    # Fence only this experiment's container if Slurm did not remove it on DOWN.
    remove_container()
    wait_until(lambda: not device_clients()[0],15,"old device users")
    record(ROOT/"fenced.json", host=HOST, stopped=cid, kfd=0)


def device_clients():
    # A system collector may keep a KFD descriptor without using a card.
    paths = list(Path("/sys/class/kfd/kfd/proc").iterdir())
    clients, monitors = [], []
    for p in paths:
        args = call("ps", "-ww", "-p", p.name, "-o", "args=")["text"].split()
        monitor = any(Path(a).name == "collector_agent.py" for a in args[:3])
        (monitors if monitor else clients).append(int(p.name))
    return clients, monitors


def serve_node(ip):
    assert HOST in ALL and OUTER_DCUS in (DCUS, "0-7"), (HOST, OUTER_DCUS)
    listener_is_free(ip, PORT + 2)
    devices = []
    for index in range(8):
        drm = Path(f"/sys/class/drm/renderD{128 + index}")
        card, = (drm / "device/drm").glob("card[0-9]*")
        busy = int((drm / "device/gpu_busy_percent").read_text())
        mem = int((drm / "device/mem_info_vram_used").read_text())
        assert busy == 0 and mem < 64 * 1024**2, (HOST, index, busy, mem)
        devices.append(dict(render=f"/dev/dri/{drm.name}", card=f"/dev/dri/{card.name}",
                            gpu_busy_pct=busy, vram_bytes=mem))
    clients, monitors = device_clients()
    assert not clients, (HOST, clients)
    image_cmd = ("docker", "image", "inspect", E["WS_IMAGE"], "--format", "{{.Id}}")
    result = call(*image_cmd)
    if result["rc"]:
        raise RuntimeError(result["text"])
    image = result["text"]
    assert image == "sha256:" + E["WS_IMAGE"]
    if HOST == A:
        for port in (PORT+270,PORT+271):
            listener_is_free(ip,port)
    (ROOT / (HOST + ".devices")).write_text(
        "renders=(" + " ".join(d["render"] for d in devices) + ")\n"
        "cards=(" + " ".join(d["card"] for d in devices) + ")\n"
    )
    hw = checked("env", "-u", "SLURM_CONF", str(PREFIX / "sbin/slurmd"), "-C")
    hardware = " ".join(re.findall(r"\b(?:CPUs|Boards|SocketsPerBoard|CoresPerSocket|ThreadsPerCore|RealMemory)=\d+", hw))
    assert "CPUs=" in hardware and "RealMemory=" in hardware, hw
    record(ROOT / (HOST + ".json"), host=HOST, ip=ip, outer=OUTER, gpu=OUTER_DCUS,
           devices=devices, monitors=monitors, hardware=hardware, image=image)
    (ROOT / (HOST + ".clock")).write_text(call("chronyc", "tracking")["text"] + "\n" if shutil.which("chronyc") else "")
    wait_until(lambda: marked(ROOT / "slurm.conf"), 935, "inner configuration")
    munge = daemon = None
    try:
        munge = start_munge()
        daemon = start(f"{HOST}.slurmd.log", "slurmd", "-D", "-d", str(PREFIX / "sbin/slurmstepd"), "-N", HOST, "-f", E["SLURM_CONF"])
        record(ROOT / (HOST + ".slurmd.json"), pid=daemon.pid, executable=str(PREFIX / "sbin/slurmd"), outer=OUTER)
        fired = False
        restored = False
        boundary = ROOT / "train/g0-r248/boundary.json"
        deadline = time.monotonic() + 6150
        while not marked(ROOT/"stop") and time.monotonic() < deadline:
            if daemon.poll() is not None:
                raise RuntimeError("inner slurmd stopped")
            if HOST == B and E["WS_CASE"] != "healthy" and not fired and marked(ROOT/"armed") and boundary.exists():
                inject(boundary)
                fired = True
            if not restored and marked(ROOT/"restore"):
                remove_container()
                record(ROOT/f"released-{HOST}.json", host=HOST, container_removed=True)
                restored = True
            time.sleep(.25)
    finally:
        try:
            remove_container()
        finally:
            end(daemon)
            end(munge)
            remaining=[int(Path("/sys/class/drm/renderD%d/device/mem_info_vram_used" % (128+i)).read_text()) for i in range(8)]
            clients, monitors = device_clients()
            record(ROOT/f"cleanup-{HOST}.json", vram=remaining, monitors=monitors, slurmd=daemon.returncode if daemon else None,
                   containers=owned(),kfd=len(clients))


def all_idle():
    desc = call("scontrol","-o","show","nodes")
    lines = [s for s in desc["text"].splitlines() if s.startswith("NodeName=")]
    return len(lines)==len(ALL) and all(state(s,"State")=="IDLE" for s in lines)


def run_job():
    verify_controller()
    args = ["sbatch","--parsable","--no-kill","--no-requeue","--time=01:30:00",
            "--partition=validation","-N32","-n32","--ntasks-per-node=1","-c112","-w",",".join(TRAIN),
            "--gres=gpu:Hygon:8","--mem=400G","--job-name="+NAME,"--output="+str(ROOT/"batch-%j.log"),
            "--chdir="+str(ROOT),str(KIT/"batch.sh")]
    job = cmd(*args).split(";")[0]
    record(ROOT/"submit.json", job=job, command=args)
    assert job == str(FIRST_JOB), job
    say(f"{NAME} submitted inner Batch {job} A={A} B={B} C={C}")
    last = None
    deadline = time.monotonic()+5520
    while time.monotonic() < deadline:
        if marked(ROOT/"abort"):
            raise RuntimeError("experiment aborted")
        info = cmd("scontrol","-o","show","job",job)
        steps = cmd("squeue","-h","-s","-j",job,"-o","%i %j %N",check=False)
        stage = state(info,"JobState")
        sample = (stage,state(info,"NodeList"),steps)
        if sample != last:
            log("allocation.jsonl","STATUS",job=job,info=info,steps=steps,hosts=sample[1],state=stage,
                nodes=cmd("scontrol","-o","show","nodes"))
            say(str(sample))
            last = sample
        if stage not in ("RUNNING","PENDING","CONFIGURING","COMPLETING","RESIZING"):
            record(ROOT/"final.json", job=job, snapshot=info, steps=steps)
            if stage!="COMPLETED" or state(info,"ExitCode")!="0:0" or state(info,"Restarts")!="0":
                raise RuntimeError(f"inner job final status {stage}: {state(info,'ExitCode')}")
            return
        time.sleep(1)
    raise TimeoutError("inner Batch did not exit")


def restore():
    verify_controller()
    pending = cmd("squeue","-h","-o","%i %j").splitlines()
    for entry in pending:
        job,name = entry.split()
        if name in (NAME, "ws-expand-"+str(FIRST_JOB)) and job != E["NK_OUTER"]:
            cmd("scancel",job,check=False)
    mark(ROOT/"restore")
    wait_until(lambda: all(marked(ROOT/f"released-{h}.json") for h in ALL),125,"release")
    if "DOWN" in state(node_info(B),"State"):
        cmd("scontrol","update",f"NodeName={B}","State=RESUME")
    wait_until(all_idle,110,"all private nodes IDLE")
    record(ROOT/"released.json",nodes=cmd("scontrol","-o","show","nodes"),
           jobs=cmd("squeue","-h"),steps=cmd("squeue","-h","-s"))


def controller(ip):
    assert HOST == CTL
    listener_is_free(ip, PORT + 1)
    record(ROOT / "controller.json", host=HOST, ip=ip, outer=OUTER)
    wait_until(lambda: all(marked(ROOT / (node + ".json")) for node in ALL), 110, "hardware and GPU inventory")
    write_config(ip)
    munge = daemon = None
    try:
        wait_until(lambda: (LOCAL/"munge.socket.2").exists(),25,"shared private munge")
        daemon = start("slurmctld.log", "slurmctld", "-D", "-f", E["SLURM_CONF"])
        wait_until(all_idle, 110, "inner nodes IDLE")
        for dest, command in (("inner-version.txt", ["sinfo", "--version"]),
                              ("inner-config.txt", ["scontrol", "show", "config"]),
                              ("inner-nodes.txt", ["scontrol", "-o", "show", "nodes"]),
                              ("binary-sha256.txt", ["sha256sum", *(str(PREFIX / path) for path in (
                                  "bin/srun", "bin/sbatch", "sbin/slurmd", "sbin/slurmctld"
                              ))])):
            (ROOT / dest).write_text(checked(*command, timeout=25) + "\n")
        try:
            run_job()
        finally:
            restore()
    finally:
        end(daemon)
        end(munge)
        mark(ROOT/"stop")
        record(ROOT/"cleanup-controller.json", slurmctld=daemon.returncode if daemon else None)


def terminate(signum, frame):
    raise SystemExit(128 + signum)


def main():
    expected = E["NK_CTL_JOB"] if sys.argv[1] == "controller" else E["NK_OUTER"]
    assert OUTER.split(".")[0] == expected, OUTER
    ip = get_ip()
    for key in list(E):
        if key.startswith(("SLURM_", "SBATCH_", "SALLOC_", "SRUN_", "PMI_", "PMIX_")) or key in {
            "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "MUNGE_SOCKET", "LD_PRELOAD"
        }:
            del E[key]
    E["PATH"] = f"{PREFIX}/bin:{PREFIX}/sbin:{E['NK_MUNGE']}/bin:{E['NK_MUNGE']}/sbin:" + E["PATH"]
    E["LD_LIBRARY_PATH"] = f"{PREFIX}/lib:{PREFIX}/lib/slurm:{E['NK_MUNGE']}/lib"
    E["SLURM_CONF"] = str(ROOT / "slurm.conf")
    if sys.argv[1] == "controller":
        return controller(ip)
    LOCAL.mkdir(mode=0o700)
    for name in ("state", "spool"):
        (LOCAL / name).mkdir()
    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    try:
        serve_node(ip)
    finally:
        shutil.rmtree(LOCAL)


if __name__ == "__main__":
    main()
