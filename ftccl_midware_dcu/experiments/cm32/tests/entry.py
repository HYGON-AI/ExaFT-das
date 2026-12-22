# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Exercise actual batch arguments, CM, rank placement and FTCCL planning offline."""
from pathlib import Path
import os, sys, json, subprocess, tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

from cleanup import CASES
from matrix import select_nodes
base = Path(__file__).resolve().parents[1]
stack = base/"stack"

hosts = [f"host{i:02d}" for i in range(33)]
owners = {n:str(100+i%2) for i,n in enumerate(hosts)}

def run():
    for name, flag in CASES.items():
        mode, num = name.split("-")
        chosen = select_nodes(owners,[],mode,[])
        assert chosen == hosts[:32 if mode == "healthy" else 33]
        assert not select_nodes({n:"100" for n in hosts[:32]}, [], "warm", [])
        assert select_nodes(owners,hosts[:32],"warm",[]) == hosts
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root/"allowed.hosts").write_text("\n".join(chosen)+"\n")
            args = (base/"experiment/batch.sh").read_text().split("exec python3 -Bu ",1)[1]
            env = dict(os.environ, NK_ROOT=str(root), NK_KIT=str(base/"experiment"),
                       WS_CASE=mode, WS_ACCUM=str(flag).lower(), SLURM_JOB_ID="4711", NK_PORT="32220")
            script = 'source ./env.sh; export PYTHONPATH="$PYTHONPATH:$1/cm:$1/ftccl/scripts:$1/ftccl/python:$1/lib"; "$2" -B tests/entry.py '+args
            p = subprocess.run(["bash","-ec",script,"offline",str(stack),sys.executable],
                               env=env,cwd=base,text=True,capture_output=True,timeout=25)
            if p.returncode:
                print((p.stdout+p.stderr)[-2600:])
                p.check_returncode()
            print(name, p.stdout.strip().splitlines()[-1])

def check():
    from cluster_manager.main import main
    from cm_ftccl.launcher import WarmLauncher
    from ftccl_megatron_patch.recovery_strategies.Warm_Standby import runtime
    root = Path(os.environ["NK_ROOT"])
    mode = os.environ["WS_CASE"]
    source = dict(step=8, job="4711", generation=0, samples=512, world=256)
    class Allocation:
        def __init__(self,*args):
            self.hosts,self.protected,self.mode,self.root = hosts[:32],hosts[31],mode,root
            self.failure_step = 9
        def verify_initial(self): pass
        def reserve(self, spare): assert spare == hosts[32] and mode != "healthy"
        def arm(self): assert mode != "healthy"
        def lost_host(self): return self.protected
        def transfer(self, failed, spare, replacement):
            assert replacement == hosts[:31]+[hosts[32]] and failed==hosts[31] and spare==hosts[32]
    class Worker:
        def __init__(self,args,slot,**kw):
            self.slot, self.command = slot, {}
        def wait(self,*args,**kw): return self.slot
        def ready(self): return self.slot
        def exit_status(self): return None
        def release(self,*args): self.command["activate"] = {"worker":self.slot}
        def rejoin(self,*args): self.command["rejoin"] = {"worker":self.slot}
        def activate(self,*args): assert mode=="warm"
        def cancel(self): pass
        def join(self): pass
    def started(launcher):
        sup=launcher.supervisor
        assert len(sup.active)==256 and len(sup.spares)==(8 if mode=="warm" else 0)
        assert launcher.targets==tuple(range(248,256)) and sup.args.recipe=="/opt/ws7/deepseek.py"
        assert "ddp.reduce_scatter_with_fp32_accumulation="+os.environ["WS_ACCUM"] in sup.args.recipe_args
        (launcher.root/"committed.json").write_text(json.dumps(source))
        return True
    with patch.dict(sys.modules, {"allocation":NS(Allocation=Allocation)}), \
         patch("cluster_manager.controller.distributed_job_manager.SlurmMgr"), \
         patch("cm_ftccl.launcher.ControlServer"), patch.object(runtime,"Worker",Worker), \
         patch.object(WarmLauncher, "training_started",started), \
         patch.object(WarmLauncher,"wait_for_progress",return_value=dict(source,step=12,generation=1)), \
         patch.object(runtime.Supervisor,"monitor",return_value=None),patch.object(sys,"argv",sys.argv[1:]):
        main()
    events=[json.loads(s) for s in (root/"controller.jsonl").read_text().splitlines()]
    assert events[-1]["state"]=="COMPLETE"
    assert [e["command"] for e in events if e["event"]=="COMMAND"] == ["START_TRAINING"]+([] if mode=="healthy" else ["REPLACE_NODE"])
    assert (root/"train/plan.json").exists() == (mode!="healthy")
    print("PASS 256 ranks, "+{"cold":"8 launches","warm":"8 activations","healthy":"no replacement"}[mode])

if __name__=="__main__":
    check() if len(sys.argv)>1 else run()
