# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Worker-side CAR state publication; recovery execution stays in the adapter."""
import os
from pathlib import Path

from . import migration


def device_fingerprint():
    import torch

    properties = torch.cuda.get_device_properties(0)
    return {"device": properties.name, "memory_bytes": properties.total_memory,
            "torch": str(torch.__version__), "hip": torch.version.hip}


def publish_snapshot(root, plan, rank, payload, topology, training_seconds, save):
    snapshot = payload["state"]
    complete = (bool(snapshot.model_state_dicts) and snapshot.optimizer_state_dict is not None
                and snapshot.cpu_rng_state is not None
                and all(key in payload for key in ("python_rng", "numpy_rng", "tracker_rng")))
    if not complete:
        raise ValueError("CAR requires complete training state before publication")
    directory = Path(root) / f"iteration.{snapshot.iteration}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"snapshot.{rank}.pt"
    temporary = path.with_suffix(f".tmp.{os.getpid()}")
    with temporary.open("xb") as output:
        save(payload, output)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)
    migration.write_json(directory / f"snapshot.{rank}.json", {
        "rank": rank, "pid": os.getpid(), "iteration": snapshot.iteration,
        "world_size": plan.world_size, "topology": topology,
        "consumed_train_samples": snapshot.consumed_train_samples,
        "target_samples": topology["train_iters"] * topology["global_batch_size"],
        "training_seconds": training_seconds, "state_complete": complete,
        "sha256": migration.file_digest(path), "digest": payload["digest"],
    })
