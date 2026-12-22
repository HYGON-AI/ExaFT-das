# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Check participating ranks, async completion, and the on-disk native DCP layout."""

from pathlib import Path
import json
import sys
import zipfile
import hashlib
import io


def checkpoint_inventory(directory, *, rng=True):
    import torch
    from torch.distributed.checkpoint import FileSystemReader
    from megatron.core.dist_checkpointing import load_common_state_dict

    metadata = FileSystemReader(directory).read_metadata()
    keys = sorted(metadata.state_dict_metadata)
    common = load_common_state_dict(directory)
    progress = torch.load(directory / "train_state.pt", map_location="cpu", weights_only=True)
    file_extents = {}
    for storage in metadata.storage_data.values():
        end = storage.offset + storage.length
        file_extents[storage.relative_path] = max(end, file_extents.get(storage.relative_path, 0))
    assert file_extents, directory
    for name, size in file_extents.items():
        assert (directory / name).stat().st_size >= size > 0, (name, size)
    assert common["iteration"] == progress["step"].item(), common.keys()
    assert "opt_param_scheduler" in common, common.keys()
    categories = {
        "model": [key for key in keys if key.startswith(("decoder.", "embedding.", "output_layer.", "model."))],
        "optimizer": [key for key in keys if key.startswith("optimizer")],
        "rng": [key for key in keys if "rng_state" in key],
    }
    assert categories["model"] and categories["optimizer"], (categories, keys[:35], sorted(common))
    assert bool(categories["rng"]) == rng, categories["rng"]
    return {
        "step": progress["step"].item(),
        "samples": progress["consumed_train_samples"].item(),
        "scheduler": common["opt_param_scheduler"],
        "key_counts": {name: len(entries) for name, entries in categories.items()},
        "example_keys": {name: entries[:3] for name, entries in categories.items()},
        "files": file_extents,
    }


def verify(root, world, steps, batch, *, zero_writer=False):
    case = root / "checkpoints"
    all_events = []
    for rank in range(world):
        events = [json.loads(line) for line in (root / f"events.g0.r{rank}.jsonl").read_text().splitlines()]
        start = events[0]
        assert start["event"] == "started" and start["world"] == world and start["rank"] == rank, start
        assert any("libftccl_midware.so" in path for path in start["libraries"]), start
        assert start["optimizer"].startswith("apex."), start
        saved = [event for event in events if event["event"] == "submitted"]
        committed = [event for event in events if event["event"] == "committed"]
        assert [event["step"] for event in saved] == steps, saved
        assert [event["step"] for event in committed] == steps, committed
        assert all(event["queue_cpu_shm"] and event["worker_cpu_shm"] and event["pending"] > 0 for event in saved), saved
        if rank == 0:
            assert all(event["tracker"] is None or event["tracker"] < event["step"] for event in saved), saved
            assert [event["tracker"] for event in committed] == steps, committed
        for submit, complete in zip(saved, committed):
            assert submit["wall_ns"] < complete["wall_ns"], (submit, complete)
        assert events[-1]["event"] == "finished", events[-1]
        all_events.append(saved)
    assert int((case / "latest_checkpointed_iteration.txt").read_text()) == steps[-1]
    inventory = [checkpoint_inventory(case / f"iter_{step:07d}", rng=not zero_writer) for step in steps]
    for step, saved in zip(steps, inventory):
        assert saved["step"] == step and saved["samples"] == step * batch, saved
        assert saved["scheduler"]["num_steps"] == step * batch, saved
    writer_ranks = {step: [r for r in range(world) if all_events[r][i]["writer"]]
                    for i, step in enumerate(steps)}
    if zero_writer:
        assert all(0 < len(ranks) < world for ranks in writer_ranks.values()), writer_ranks
    return {
        "status": "PASS", "world_size": world, "checkpoint_inventory": inventory,
        "writer_ranks": writer_ranks,
    }


class FileRegion(io.RawIOBase):
    def __init__(self, path, offset, length):
        self.stream = path.open("rb")
        self.offset = offset
        self.length = length
        self.position = 0

    def seek(self, delta, whence=0):
        origins = {0: 0, 1: self.position, 2: self.length}
        self.position = origins[whence] + delta
        return self.position

    def tell(self):
        return self.position

    def read(self, size=-1):
        remaining = max(0, self.length - self.position)
        self.stream.seek(self.offset + self.position)
        content = self.stream.read(remaining if size < 0 else min(size, remaining))
        self.position += len(content)
        return content

    def readinto(self, buffer):
        content = self.read(len(buffer))
        buffer[:len(content)] = content
        return len(content)

    def seekable(self):
        return True

    def readable(self):
        return True

    def close(self):
        self.stream.close()
        super().close()


def state_digest(value):
    import numpy as np
    import torch

    digest = hashlib.sha256()

    def update(item):
        digest.update(type(item).__name__.encode() + b":")
        if isinstance(item, dict):
            for key in sorted(item, key=repr):
                update(key)
                update(item[key])
        elif isinstance(item, (tuple, list)):
            for value in item:
                update(value)
        elif isinstance(item, torch.Tensor):
            digest.update(str((item.dtype, tuple(item.shape))).encode())
            digest.update(item.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
        elif isinstance(item, np.ndarray):
            digest.update(str((item.dtype, item.shape)).encode())
            digest.update(item.tobytes())
        elif isinstance(item, io.BytesIO):
            digest.update(item.getbuffer())
        else:
            digest.update(repr(item).encode())
        digest.update(b"\0")

    update(value)
    return digest.hexdigest()


def checkpoint_fingerprint(directory):
    import torch
    from torch.distributed.checkpoint import FileSystemReader
    from torch.distributed.checkpoint.metadata import TensorStorageMetadata
    from megatron.core.dist_checkpointing import load_common_state_dict

    common = load_common_state_dict(directory)
    meta = FileSystemReader(directory).read_metadata()
    info = checkpoint_inventory(directory)
    result = {"model": {}, "optimizer": {}, "rng": {}, "scheduler": info["scheduler"],
              "step": info["step"], "samples": info["samples"]}
    for index, storage in meta.storage_data.items():
        key = index.fqn
        if key.startswith("optimizer"):
            category = "optimizer"
        elif "rng_state" in key:
            category = "rng"
        elif key.startswith(("decoder.", "embedding.", "output_layer.", "model.")):
            category = "model"
        else:
            continue
        name = f"{key}@{list(index.offset) if index.offset is not None else '-'}"
        with FileRegion(directory / storage.relative_path, storage.offset, storage.length) as stream:
            if isinstance(meta.state_dict_metadata[key], TensorStorageMetadata):
                with zipfile.ZipFile(stream) as archive:
                    tensors = [entry for entry in archive.namelist() if "/data/" in entry]
                    assert tensors, name
                    digest = hashlib.sha256()
                    for tensor in tensors:
                        with archive.open(tensor) as data:
                            while chunk := data.read(8 << 20):
                                digest.update(chunk)
                    value = digest.hexdigest()
            else:
                value = state_digest(torch.load(stream, weights_only=False, map_location="cpu"))
        assert name not in result[category], name
        result[category][name] = value
    result["optimizer"]["common_state"] = state_digest(common.get("optimizer"))
    assert all(result[field] for field in ("model", "optimizer", "rng"))
    return result


if __name__ == "__main__":
    root, world, end, interval, batch, *options = sys.argv[1:]
    root = Path(root)
    first = int(options[0]) if options else int(interval)
    steps = list(range(first, int(end) + 1, int(interval)))
    result = verify(root, int(world), steps, int(batch), zero_writer="zero-writer" in options)
    if "fingerprint" in options:
        for step in steps:
            path = root / "checkpoints" / f"iter_{step:07d}"
            (root / f"fingerprint.{step}.json").write_text(json.dumps(checkpoint_fingerprint(path), indent=2) + "\n")
    (root / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
