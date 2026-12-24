"""Create a private pair of patched source trees. Never patch either source checkout."""
from hashlib import sha256
import json
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
WARM = "python/exaft_megatron_patch/recovery_strategies/Warm_Standby"
EXCLUDE = shutil.ignore_patterns("__pycache__", "*.pyc", ".git", "*.so", "*.log")


def stage(cm, ft):
    target = ROOT / "stack"
    if target.exists():
        raise FileExistsError("Use a fresh directory. The existing stack belongs to another run.")
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        new = Path(tmp) / "stack"
        shutil.copytree(cm / "cluster_manager", new / "cm/cluster_manager", ignore=EXCLUDE)
        shutil.copytree(ft / "python", new / "exaft/python", ignore=EXCLUDE)
        scripts = new / "exaft/scripts"
        scripts.mkdir()
        name = "run_megatron_bridge_warm_standby.py"
        shutil.copy2(ft / "scripts" / name, scripts / name)
        files = ["cm/cluster_manager/" + f + ".py" for f in (
            "main", "controller/distributed_job_manager", "runtime/job_state_machine",
            "launcher/launcher_factory", "node_management/node_pool", "node_management/slurm_manager",
            "node_management/node_blacklist_manager")]
        files += ["exaft/" + WARM + "/" + p.name for p in sorted((ft / WARM).glob("*.py"))]
        hashes = {f: sha256((new / f).read_bytes()).hexdigest() for f in files}
        if hashes != json.loads((ROOT / "base.json").read_text()):
            raise RuntimeError("The source revisions differ from the validated integrations")
        for project in ("cm", "exaft"):
            with (ROOT / "patches" / (project + ".patch")).open("rb") as patch:
                subprocess.run(["patch", "-p1", "-F", "0", "-f"], cwd=new / project,
                               stdin=patch, check=True)
        new.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cm", type=Path, help="Directory containing the cluster_manager package")
    args = parser.parse_args()
    stage(args.cm.resolve(), ROOT.parents[1])
