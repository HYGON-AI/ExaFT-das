"""Extract per-rank evidence for one completed CM matrix round on a CPU step."""
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

from cleanup import CASES, ROOT, SHARE, read
from experiment.libraries import is_middleware


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def export(case, bundle):
    name = case.name
    recovery = not name.startswith("healthy")
    done = read(case / "complete.json")
    assert done["removed"] and done["name"] == name and done["accum"] == CASES[name]
    assert not (SHARE / ("ckpt-" + name)).exists()
    control = {r["event"]: r for r in rows(case / "controller.jsonl")}
    if "EXAFT_REQUEST" not in control and "FTCCL_REQUEST" in control:
        control["EXAFT_REQUEST"] = control["FTCCL_REQUEST"]
    hosts = (case / "allowed.hosts").read_text().split()
    release = read(case / "released.json")
    assert not release["jobs"] and not release["steps"] and "COMPLETED" in control
    cleanup = {h: read(case / f"cleanup-{h}.json") for h in hosts}
    assert all(not d["kfd"] and d["containers"] is None and len(d["vram"]) == 8
               and max(d["vram"]) < 64*1024**2 for d in cleanup.values())
    summary = dict(done, inner_job=control["COMPLETED"]["job"], hosts=len(hosts),
                   max_released_vram_bytes=max(max(d["vram"]) for d in cleanup.values()))
    if recovery:
        inject = read(case / "inject-start.json")
        start = inject["epoch_ns"]
        plan = control["PLAN_EXECUTED"]
        summary.update(inject_ns=start, node=inject["host"], spare=control["REPLACEMENT"]["new"],
                       source=control["REPLACEMENT"]["source_step"],
                       plan={k:len(plan[k]) for k in ("rejoin","activate","launch")})
        times = {k: control[k]["ns"] for k in
                 ("NODE_DOWN", "REPLACEMENT", "EXAFT_REQUEST", "PLAN_EXECUTED", "RECOVERY_ACK")}
    rank_times, updates, configs = [], [], []
    for rank in range(256):
        for generation in range(1 + int(recovery)):
            folder = f"g0-r{rank}" if not generation else (
                f"rejoin1-r{rank}" if rank < 248 else f"g1-r{rank}")
            root = case / "train" / folder
            audit = rows(root / "audit.jsonl")
            events = rows(root / "events.jsonl")
            cfg, = [e for e in audit if e["event"] == "config"]
            configs.append(cfg)
            for e in audit:
                if e["event"] == "update":
                    updates.append(dict(rank=rank, generation=generation, **e))
            marks = {e["step"]:e["ns"] for e in audit if e["event"]=="update"}
            commits = {e["step"]:e["ns"] for e in events if e["event"]=="COMMITTED"}
            row = dict(rank=rank, generation=generation, host=cfg["host"], device=cfg["device"],
                       update_ns=marks, commit_ns=commits)
            if generation:
                row["restore_ns"], = [e["ns"] for e in events if e["event"]=="RESTORED" and e["step"]==8]
            rank_times.append(row)
    summary["implementations"] = sorted(set(c["impl"] for c in configs))
    summary["exaft_records"] = sum(any(is_middleware(lib) for lib in c["libraries"]) for c in configs)
    if recovery:
        replay = [r for r in rank_times if r["generation"]]
        assert len(replay) == 256
        times["RESTORED_8"] = max(r["restore_ns"] for r in replay)
        times["REPLAY_9"] = max(r["update_ns"][9] for r in replay)
        times["NEW_10"] = max(r["update_ns"][10] for r in replay)
        times["COMMITTED_12"] = max(r["commit_ns"][12] for r in replay)
        summary["seconds_from_injection"] = {k: round((v-start)/1e9,6) for k,v in times.items()}
    for key, data in (("rank_times", rank_times), ("updates", updates), ("config", configs),
                      ("release", cleanup), ("summary", summary)):
        bundle.writestr(f"{name}/{key}.json",json.dumps(data,indent=2))
    paths = ["complete.json","precision.json","receipts.json","placement.tsv","reclaimed.json",
             "tracker.txt","cleanup-controller.json","workers.exited","invocation.txt","sources.sha256"]
    for path in [case / p for p in paths] + sorted(case.glob("vs-*.json")):
        bundle.write(path,str(path.relative_to(ROOT)))
    return summary


if __name__ == "__main__":
    assert Path.cwd() == ROOT and os.environ.get("SLURM_STEP_ID")
    flag, = sys.argv[1:]
    assert flag in ("false","true")
    cases = [ROOT / n for n,accum in CASES.items() if str(accum).lower() == flag]
    target = ROOT / f"evidence-{flag}.zip"
    with ZipFile(target.with_suffix(".tmp"),"w",compression=ZIP_DEFLATED) as out:
        for case in cases:
            print(json.dumps(export(case,out)),flush=True)
        for source in ("round_report.py","precision.py","cleanup.py","experiment/libraries.py"):
            out.write(source)
    target.with_suffix(".tmp").replace(target)
    print("EXPORTED",target.name,flush=True)
