# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Fixed-rank migration protocol. No torch or Megatron dependencies."""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("x") as output:
        json.dump(value, output, sort_keys=True)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def read_json(path: Path) -> dict:
    with path.open() as source:
        return json.load(source)


def wait_json(path: Path, timeout: float) -> dict:
    deadline = time.monotonic() + timeout
    while not path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"waiting for {path}")
        time.sleep(0.1)
    return read_json(path)


def file_digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


@dataclass(frozen=True)
class Placement:
    rank: int
    host: str
    device: int
    incarnation: int = 0


@dataclass(frozen=True)
class MigrationPlan:
    generation: int
    iteration: int
    before: tuple[Placement, ...]
    after: tuple[Placement, ...]
    victims: tuple[int, ...]

    @property
    def world_size(self) -> int:
        return len(self.before)

    def validate(self) -> None:
        if self.generation != 1 or self.iteration < 1:
            raise ValueError("the first migration release supports one event after iteration >= 1")
        world = tuple(range(self.world_size))
        if not world or tuple(p.rank for p in self.before) != world or tuple(p.rank for p in self.after) != world:
            raise ValueError("migration must preserve the ordered logical rank set")
        if not self.victims or len(set(self.victims)) != len(self.victims) or not set(self.victims) <= set(world):
            raise ValueError("invalid migration victims")
        if 0 in self.victims:
            raise ValueError("rank 0 migration requires an independent rendezvous owner")
        if any(p.incarnation != 0 for p in self.before):
            raise ValueError("initial workers must have incarnation 0")
        old_devices = {(p.host, p.device) for p in self.before}
        for placement_set in (self.before, self.after):
            if len({(p.host, p.device) for p in placement_set}) != self.world_size:
                raise ValueError("workers must use distinct host/device slots")
            if any(not p.host or p.host.startswith('-') or p.device < 0 or p.incarnation < 0 for p in placement_set):
                raise ValueError("invalid worker placement")
        for old, new in zip(self.before, self.after):
            if old.rank in self.victims:
                if (new.host, new.device) in old_devices or new.incarnation != old.incarnation + 1:
                    raise ValueError("replacement requires a spare device and a new incarnation")
            elif old != new:
                raise ValueError("survivor placement and incarnation must remain unchanged")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> MigrationPlan:
        plan = cls(
            generation=int(value["generation"]), iteration=int(value["iteration"]),
            before=tuple(Placement(**p) for p in value["before"]),
            after=tuple(Placement(**p) for p in value["after"]),
            victims=tuple(value["victims"]),
        )
        plan.validate()
        return plan


def commit_snapshot(root: Path, plan: MigrationPlan) -> dict:
    """Commit only a complete, internally consistent set of immutable rank files."""
    plan.validate()
    records = []
    for rank in range(plan.world_size):
        record = read_json(root / f"snapshot.{rank}.json")
        if record["rank"] != rank or record["iteration"] != plan.iteration or record["world_size"] != plan.world_size:
            raise ValueError(f"snapshot identity mismatch for rank {rank}")
        path = root / f"snapshot.{rank}.pt"
        if record["sha256"] != file_digest(path):
            raise ValueError(f"snapshot checksum mismatch for rank {rank}")
        records.append(record)
    for field in ("topology", "consumed_train_samples"):
        if any(record[field] != records[0][field] for record in records):
            raise ValueError(f"snapshot {field} differs across ranks")
    manifest = {"generation": plan.generation, "iteration": plan.iteration, "ranks": records}
    write_json(root / "committed.json", manifest)
    return manifest


def validate_snapshot(root: Path, plan: MigrationPlan, rank: int, topology: dict) -> Path:
    manifest = read_json(root / "committed.json")
    if manifest["generation"] != plan.generation or manifest["iteration"] != plan.iteration:
        raise ValueError("snapshot commit does not match migration generation/iteration")
    records = manifest["ranks"]
    if len(records) != plan.world_size or [r["rank"] for r in records] != list(range(plan.world_size)):
        raise ValueError("snapshot commit does not cover the logical world")
    record = records[rank]
    if record["topology"] != topology or record["iteration"] != plan.iteration or record["world_size"] != plan.world_size:
        raise ValueError("replacement topology or iteration differs from snapshot")
    path = root / f"snapshot.{rank}.pt"
    if record["sha256"] != file_digest(path):
        raise ValueError(f"snapshot checksum mismatch for rank {rank}")
    return path
