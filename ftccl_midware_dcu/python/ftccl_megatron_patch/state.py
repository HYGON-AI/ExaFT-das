# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
import json
import os
import random
import sys
import time
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Optional, Sequence


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.lower() not in {"0", "false", "no", "off"}


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return int(value)


def log(message: str, level: int = 1) -> None:
    if _env_int("FTCCL_PATCH_LOG_LEVEL", _env_int("FTCCL_LOG_LEVEL", 1)) >= level:
        rank = os.environ.get("RANK", "?")
        print(f"[ftccl-python][rank {rank}] {message}", file=sys.stderr, flush=True)


@dataclass(frozen=True)
class BypassView:
    active: bool
    generation: int
    parent_world_size: int
    failed_rank: int
    global_rank: int
    survivor_ranks: tuple[int, ...]
    failed_ranks: tuple[int, ...] = ()

    @property
    def survivor_count(self) -> int:
        return len(self.survivor_ranks)

    @property
    def is_victim(self) -> bool:
        failed = self.failed_ranks or (self.failed_rank,)
        return self.global_rank in failed

    @property
    def survivor_rank(self) -> Optional[int]:
        if self.global_rank not in self.survivor_ranks:
            return None
        return self.survivor_ranks.index(self.global_rank)


def enabled() -> bool:
    return _env_flag("FTCCL_ENABLE", True) and _env_flag("FTCCL_PATCH_ENABLE", True)


def recovery_mode() -> str:
    mode = os.environ.get("FTCCL_RECOVERY_MODE", "dp").strip().lower()
    if mode not in {"dp", "hsdp"}:
        raise ValueError(
            "FTCCL_RECOVERY_MODE must be 'dp' or 'hsdp', "
            f"got {mode!r}"
        )
    return mode


def bypass_dir() -> Path:
    return Path(os.environ.get("FTCCL_BYPASS_DIR", "/tmp/ftccl_bypass"))


def parent_world_size() -> int:
    return _env_int("FTCCL_BYPASS_WORLD_SIZE", _env_int("WORLD_SIZE", 8))


def failed_rank() -> int:
    failed_file = bypass_dir() / "failed_rank"
    if failed_file.exists():
        try:
            return int(failed_file.read_text().strip())
        except Exception:
            pass
    return _env_int("FTCCL_BYPASS_DEAD_RANK", parent_world_size() - 1)


def global_rank() -> int:
    return _env_int("RANK", _env_int("LOCAL_RANK", 0))


def failed_ranks() -> tuple[int, ...]:
    failed_file = bypass_dir() / "failed_ranks"
    if failed_file.exists():
        try:
            raw = failed_file.read_text().strip()
            if raw:
                return tuple(sorted({int(item) for item in raw.split(",") if item != ""}))
        except Exception:
            pass
    return (failed_rank(),)


def survivor_ranks() -> tuple[int, ...]:
    survivors_file = bypass_dir() / "survivors"
    if survivors_file.exists():
        try:
            raw = survivors_file.read_text().strip()
            if raw:
                return tuple(int(item) for item in raw.split(",") if item != "")
        except Exception:
            pass
    failed = set(failed_ranks())
    return tuple(rank for rank in range(parent_world_size()) if rank not in failed)


def _active_marker_exists(rank: int, dead: int) -> bool:
    root = bypass_dir()
    if (root / "survivors").exists():
        return True
    if rank == dead and (root / f"killed.{dead}").exists():
        return True
    if rank != dead and (root / f"activate.{rank}").exists():
        return True
    return False


def current_view() -> BypassView:
    if not enabled():
        failed = failed_ranks()
        return BypassView(False, 0, parent_world_size(), failed[0], global_rank(), survivor_ranks(), failed)

    world = parent_world_size()
    failed = failed_ranks()
    dead = failed[0]
    rank = global_rank()
    active = _active_marker_exists(rank, dead)
    gen = 1 if active else 0
    gen_file = bypass_dir() / "generation"
    if gen_file.exists():
        try:
            gen = int(gen_file.read_text().strip())
            active = gen > 0
        except Exception:
            pass
    return BypassView(active, gen, world, dead, rank, survivor_ranks(), failed)


def victim_data_mode() -> str:
    return os.environ.get("FTCCL_PATCH_VICTIM_DATA_MODE", "keep").lower()


def after_bypass_global_batch_size() -> Optional[int]:
    value = os.environ.get("FTCCL_PATCH_GLOBAL_BATCH_SIZE_AFTER_BYPASS")
    if not value:
        return None
    return int(value)


def grad_compensation_strategy() -> str:
    return os.environ.get("FTCCL_PATCH_GRAD_COMPENSATION", "survivor_global_batch").lower()


def grad_compensation_scale(view: BypassView) -> float:
    strategy = grad_compensation_strategy()
    if not view.active or view.survivor_count <= 0:
        return 1.0
    if strategy in {"", "0", "off", "none", "survivor_mean", "survivor_global_batch"}:
        return 1.0
    if strategy in {"old_world_size", "old-world-size", "old_world"}:
        return float(view.parent_world_size) / float(view.survivor_count)
    if strategy in {"zero_missing_average", "zero-missing-average", "zero_missing"}:
        return float(view.survivor_count) / float(view.parent_world_size)
    if strategy == "custom":
        return float(os.environ.get("FTCCL_PATCH_GRAD_COMPENSATION_SCALE", "1.0"))
    raise ValueError(
        "unknown FTCCL_PATCH_GRAD_COMPENSATION="
        f"{strategy!r}; expected survivor_global_batch, old_world_size, "
        "zero_missing_average, custom, or off"
    )


def pause_after_iter() -> Optional[int]:
    value = os.environ.get("FTCCL_PATCH_PAUSE_AFTER_ITER")
    if value is None or value == "":
        return None
    return int(value)


def touch_marker(name: str, text: str = "") -> None:
    root = bypass_dir()
    root.mkdir(parents=True, exist_ok=True)
    path = root / name
    tmp = root / f"{name}.tmp.{os.getpid()}"
    tmp.write_text(text)
    tmp.replace(path)


def marker_exists(name: str) -> bool:
    return (bypass_dir() / name).exists()


def wait_marker(name: str, timeout_sec: int = 300) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if marker_exists(name):
            return True
        time.sleep(0.05)
    return False


def rollback_enabled() -> bool:
    return _env_flag("FTCCL_PATCH_ROLLBACK_ENABLE", True)


def rollback_max_retries() -> int:
    return _env_int("FTCCL_PATCH_ROLLBACK_MAX_RETRIES", 1)


def rollback_timeout_sec() -> int:
    return _env_int("FTCCL_PATCH_ROLLBACK_TIMEOUT_SEC", 300)


def is_recoverable_comm_error(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    needles = (
        "nccl",
        "processgroupnccl",
        "disterror",
        "distbackenderror",
        "system error",
        "unhandled cuda error",
        "connection closed",
        "connection reset",
        "collective",
    )
    return any(needle in text for needle in needles)


def wait_survivor_markers(prefix: str, generation: int, iteration: int, timeout_sec: int) -> bool:
    view = current_view()
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if all(marker_exists(f"{prefix}.{rank}.{generation}.{iteration}") for rank in view.survivor_ranks):
            return True
        time.sleep(0.05)
    return False

@dataclass(frozen=True)
class HsdpReplicaChoice:
    logical_replica: int
    requested_ranks: tuple[int, ...]
    failed_ranks: tuple[int, ...]
    closure_ranks: tuple[int, ...]
    dense_replicas: tuple[tuple[int, ...], ...]
    expert_replicas: tuple[tuple[int, ...], ...]
    closure_mode: str


def _arg_int(args, name: str, default: int) -> int:
    value = getattr(args, name, default)
    if value is None:
        return default
    return int(value)


def _arg_bool(args, name: str, default: bool = False) -> bool:
    return bool(getattr(args, name, default))


def _model_parallel_size(tp: int, pp: int, cp: int) -> int:
    return tp * pp * cp


def _expert_model_parallel_size(expert_tp: int, pp: int, ep: int) -> int:
    return expert_tp * pp * ep


def _rank_generator_order(use_tp_pp_dp_mapping: bool) -> str:
    return "tp-cp-ep-pp-dp" if use_tp_pp_dp_mapping else "tp-cp-ep-dp-pp"


def _rank_generator_groups(*, tp: int, ep: int, dp: int, pp: int, cp: int, order: str, token: str) -> tuple[tuple[int, ...], ...]:
    from megatron.core.parallel_state import RankGenerator

    generator = RankGenerator(tp=tp, ep=ep, dp=dp, pp=pp, cp=cp, order=order)
    return tuple(tuple(group) for group in generator.get_ranks(token))


def _split_partial_replicas(*, groups: tuple[tuple[int, ...], ...], ranks_per_group: int, num_distributed_optimizer_instances: int, label: str) -> tuple[tuple[int, ...], ...]:
    if num_distributed_optimizer_instances < 1:
        raise ValueError("num_distributed_optimizer_instances must be >= 1")
    if ranks_per_group % num_distributed_optimizer_instances != 0:
        raise ValueError(f"{label} ranks per group must be divisible by num_distributed_optimizer_instances")
    inner_size = ranks_per_group // num_distributed_optimizer_instances
    replicas = []
    for instance_index in range(num_distributed_optimizer_instances):
        ranks = []
        for group in groups:
            start = instance_index * inner_size
            ranks.extend(group[start : start + inner_size])
        replicas.append(tuple(sorted(ranks)))
    return tuple(replicas)


def _replica_components(replica_families) -> dict[int, tuple[int, ...]]:
    memberships = {}
    for family in replica_families:
        for ranks in family:
            for rank in ranks:
                memberships.setdefault(rank, []).append(ranks)

    components = {}
    for start in memberships:
        if start in components:
            continue
        component = {start}
        queue = [start]
        cursor = 0
        while cursor < len(queue):
            rank = queue[cursor]
            cursor += 1
            for ranks in memberships[rank]:
                for member in ranks:
                    if member not in component:
                        component.add(member)
                        queue.append(member)
        frozen = tuple(sorted(component))
        for member in frozen:
            components[member] = frozen
    return components


def _closed_ranks(seed_ranks: tuple[int, ...], replica_families: tuple[tuple[tuple[int, ...], ...], ...]) -> tuple[int, ...]:
    components = _replica_components(replica_families)
    closure = set()
    for rank in seed_ranks:
        closure.update(components.get(rank, (rank,)))
    return tuple(sorted(closure))


def _normalize_closure_mode(*, ep: int, mode: str | None, explicit: bool) -> str:
    normalized = (mode or "").strip().lower()
    if ep <= 1:
        if explicit and normalized:
            raise ValueError("replica closure mode is only valid when expert_model_parallel_size > 1")
        return ""
    if not normalized:
        return "strict"
    if normalized not in {"strict", "expand"}:
        raise ValueError("replica closure mode must be 'strict' or 'expand'")
    return normalized


def _topology_replicas(*, world_size: int, tp: int, pp: int, cp: int, ep: int, expert_tp: int, num_instances: int, use_tp_pp_dp_mapping: bool) -> tuple[int, int, tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]:
    if min(world_size, tp, pp, cp, ep, expert_tp, num_instances) < 1:
        raise ValueError("topology sizes must all be >= 1")
    dense_mp = _model_parallel_size(tp, pp, cp)
    if world_size % dense_mp != 0:
        raise ValueError(f"world_size={world_size} is not divisible by TP*PP*CP={dense_mp}")
    dp = world_size // dense_mp
    if num_instances <= 1:
        return dp, dp, (), ()
    order = _rank_generator_order(use_tp_pp_dp_mapping)
    dense_groups = _rank_generator_groups(tp=tp, ep=1, dp=dp, pp=pp, cp=cp, order=order, token="dp-cp")
    dense_replicas = _split_partial_replicas(
        groups=dense_groups,
        ranks_per_group=dp * cp,
        num_distributed_optimizer_instances=num_instances,
        label="data_parallel_size * context_parallel_size",
    )
    if ep <= 1:
        return dp, dp, dense_replicas, dense_replicas
    expert_mp = _expert_model_parallel_size(expert_tp, pp, ep)
    if world_size % expert_mp != 0:
        raise ValueError(f"world_size={world_size} is not divisible by expert_TP*PP*EP={expert_mp}")
    expert_dp = world_size // expert_mp
    expert_groups = _rank_generator_groups(tp=expert_tp, ep=ep, dp=expert_dp, pp=pp, cp=1, order=order, token="dp")
    expert_replicas = _split_partial_replicas(
        groups=expert_groups,
        ranks_per_group=expert_dp,
        num_distributed_optimizer_instances=num_instances,
        label="expert_data_parallel_size",
    )
    return dp, expert_dp, dense_replicas, expert_replicas


def _resolve_hsdp_replica_choice(args, request: dict) -> HsdpReplicaChoice:
    world_size = _arg_int(args, "world_size", parent_world_size())
    requested_replica = request.get("requested_replica", request.get("replica"))
    tp = _arg_int(args, "tensor_model_parallel_size", int(request.get("tp", 1)))
    pp = _arg_int(args, "pipeline_model_parallel_size", int(request.get("pp", 1)))
    cp = _arg_int(args, "context_parallel_size", int(request.get("cp", 1)))
    ep = _arg_int(args, "expert_model_parallel_size", int(request.get("ep", 1)))
    expert_tp = _arg_int(args, "expert_tensor_parallel_size", tp)
    num_instances = _arg_int(args, "num_distributed_optimizer_instances", int(request.get("outer", 1)))
    use_tp_pp_dp_mapping = _arg_bool(args, "use_tp_pp_dp_mapping", bool(request.get("use_tp_pp_dp_mapping", False)))
    closure_mode = _normalize_closure_mode(
        ep=ep,
        mode=request.get("closure_mode") or os.environ.get("FTCCL_HSDP_REPLICA_CLOSURE_MODE"),
        explicit=bool(request.get("closure_mode_explicit", False)),
    )
    _, _, dense_replicas, expert_replicas = _topology_replicas(
        world_size=world_size,
        tp=tp,
        pp=pp,
        cp=cp,
        ep=ep,
        expert_tp=expert_tp,
        num_instances=num_instances,
        use_tp_pp_dp_mapping=use_tp_pp_dp_mapping,
    )
    if not dense_replicas:
        raise ValueError("HSDP replica request has no removable replica candidates")
    if str(requested_replica).strip().lower() == "random":
        import random

        removable = tuple(
            index for index, ranks in enumerate(dense_replicas) if 0 not in ranks
        )
        if not removable:
            raise ValueError("HSDP replica request has no removable replica candidates")
        logical_replica = random.SystemRandom().choice(removable)
    else:
        logical_replica = int(requested_replica)
    if logical_replica < 0 or logical_replica >= len(dense_replicas):
        raise ValueError(f"logical replica {logical_replica} is out of range; valid ids are 0..{len(dense_replicas) - 1}")
    requested = dense_replicas[logical_replica]
    if ep <= 1:
        return HsdpReplicaChoice(logical_replica, requested, requested, requested, dense_replicas, (), "")
    closure = _closed_ranks(requested, (dense_replicas, expert_replicas))
    if closure_mode == "strict" and closure != requested:
        raise ValueError(
            "logical replica would split dense/expert HSDP replicas in strict mode: "
            f"requested={requested}, minimal_closure={closure}, dense_replicas={dense_replicas}, expert_replicas={expert_replicas}"
        )
    failed = closure if closure_mode == "expand" else requested
    return HsdpReplicaChoice(logical_replica, requested, failed, closure, dense_replicas, expert_replicas, closure_mode)


def _validate_hsdp_plan(args, failed_ranks: tuple[int, ...], request: dict) -> tuple[int, ...]:
    world_size = _arg_int(args, "world_size", parent_world_size())
    tp = _arg_int(args, "tensor_model_parallel_size", int(request.get("tp", 1)))
    pp = _arg_int(args, "pipeline_model_parallel_size", int(request.get("pp", 1)))
    cp = _arg_int(args, "context_parallel_size", int(request.get("cp", 1)))
    ep = _arg_int(args, "expert_model_parallel_size", int(request.get("ep", 1)))
    expert_tp = _arg_int(args, "expert_tensor_parallel_size", tp)
    num_instances = _arg_int(args, "num_distributed_optimizer_instances", int(request.get("outer", 1)))
    use_tp_pp_dp_mapping = _arg_bool(args, "use_tp_pp_dp_mapping", bool(request.get("use_tp_pp_dp_mapping", False)))
    if not failed_ranks:
        raise ValueError("HSDP recovery requires at least one failed rank")
    if any(rank < 0 or rank >= world_size for rank in failed_ranks):
        raise ValueError(f"failed ranks {failed_ranks} must be within world_size={world_size}")
    if 0 in failed_ranks:
        raise ValueError("HSDP recovery keeps rank 0 alive as the control-plane owner")
    dp, expert_dp, dense_replicas, expert_replicas = _topology_replicas(
        world_size=world_size,
        tp=tp,
        pp=pp,
        cp=cp,
        ep=ep,
        expert_tp=expert_tp,
        num_instances=num_instances,
        use_tp_pp_dp_mapping=use_tp_pp_dp_mapping,
    )
    dense_mp = _model_parallel_size(tp, pp, cp)
    expert_mp = _expert_model_parallel_size(expert_tp, pp, ep)
    active = tuple(rank for rank in range(world_size) if rank not in failed_ranks)
    if not active:
        raise ValueError("HSDP recovery cannot shrink to zero active ranks")
    if len(active) % dense_mp != 0:
        raise ValueError(f"active world size {len(active)} is not divisible by TP*PP*CP={dense_mp}")
    if ep > 1 and len(active) % expert_mp != 0:
        raise ValueError(f"active world size {len(active)} is not divisible by expert_TP*PP*EP={expert_mp}")
    if num_instances > 1:
        closure = _closed_ranks(failed_ranks, (dense_replicas, expert_replicas))
        if closure != failed_ranks:
            raise ValueError(f"HSDP recovery requires complete dense/expert replica groups; failed={failed_ranks}, minimal_closure={closure}")
        inner = (dp * cp) // num_instances
        new_dp = len(active) // dense_mp
        if (new_dp * cp) % inner != 0:
            raise ValueError("active HSDP data-parallel size is not divisible by original inner size")
        if ep > 1:
            expert_inner = expert_dp // num_instances
            new_expert_dp = len(active) // expert_mp
            if new_expert_dp % expert_inner != 0:
                raise ValueError("active expert data-parallel size is not divisible by original expert inner size")
            if new_expert_dp // expert_inner != (new_dp * cp) // inner:
                raise ValueError("dense and expert HSDP replicas shrink to different outer sizes")
    return active


def _write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def ensure_hsdp_request_plan(
    args,
    *,
    current_to_original: tuple[int, ...] | None = None,
) -> Optional[tuple[int, ...]]:
    request_path = bypass_dir() / "bypass_request.json"
    if not request_path.exists():
        return None
    try:
        request = json.loads(request_path.read_text())
    except Exception as exc:
        raise ValueError(f"failed to read bypass_request.json: {exc}") from exc
    if request.get("failed_ranks"):
        return tuple(int(rank) for rank in request["failed_ranks"])
    if request.get("requested_replica", request.get("replica")) is None:
        return None
    choice = _resolve_hsdp_replica_choice(args, request)
    active = _validate_hsdp_plan(args, choice.failed_ranks, request)
    if current_to_original is None:
        current_to_original = tuple(range(_arg_int(args, "world_size", parent_world_size())))
    if len(current_to_original) != _arg_int(args, "world_size", parent_world_size()):
        raise ValueError("current_to_original must cover the current training world")
    physical_failed_ranks = tuple(
        current_to_original[rank] for rank in choice.failed_ranks
    )
    generation = int(request.get("generation") or _env_int("FTCCL_BYPASS_GENERATION", 1))
    touch_marker("failed_rank", f"{choice.failed_ranks[0]}\n")
    touch_marker("failed_ranks", ",".join(str(rank) for rank in choice.failed_ranks) + "\n")
    touch_marker("survivors", ",".join(str(rank) for rank in active) + "\n")
    touch_marker("generation", f"{generation}\n")
    request.update(
        {
            "generation": generation,
            "failed_rank": choice.failed_ranks[0],
            "failed_ranks": list(choice.failed_ranks),
            "physical_failed_ranks": list(physical_failed_ranks),
            "survivors": list(active),
            "canonicalized_by": "ftccl-hsdp-python",
            "logical_replica": choice.logical_replica,
            "requested_ranks": list(choice.requested_ranks),
            "closure_ranks": list(choice.closure_ranks),
            "dense_replicas": [list(replica) for replica in choice.dense_replicas],
            "expert_replicas": [list(replica) for replica in choice.expert_replicas],
            "closure_mode": choice.closure_mode or "none",
        }
    )
    _write_json_atomic(request_path, request)
    if global_rank() == 0:
        log(
            "[forward-recovery] ready "
            f"failure_plan={[list(choice.failed_ranks)]} "
            f"logical_replica={choice.logical_replica} "
            f"requested={list(choice.requested_ranks)} "
            f"closure={list(choice.closure_ranks)} "
            f"survivors={list(active)}"
        )
    return choice.failed_ranks

# Full HSDP recovery state.  The file-control helpers above remain the wire
# interface used by the supervisor and C middleware.

@dataclass(frozen=True)
class ForwardRecoveryPlan:
    generation: int
    old_world_size: int
    failed_ranks: tuple[int, ...]
    active_ranks: tuple[int, ...]
    old_to_new_rank: dict[int, int]
    tensor_model_parallel_size: int = 1
    pipeline_model_parallel_size: int = 1
    context_parallel_size: int = 1
    expert_model_parallel_size: int = 1
    old_data_parallel_size: int = 1
    new_data_parallel_size: int = 1
    old_num_distributed_optimizer_instances: int = 1
    new_num_distributed_optimizer_instances: int = 1
    intra_partial_data_parallel_size: int = 1

    @property
    def new_world_size(self) -> int:
        return len(self.active_ranks)

    def is_active(self, old_rank: int) -> bool:
        return old_rank in self.old_to_new_rank

    def new_rank(self, old_rank: int) -> int:
        return self.old_to_new_rank[old_rank]

    def to_dict(self) -> dict:
        data = dict(self.__dict__)
        data["failed_ranks"] = list(self.failed_ranks)
        data["active_ranks"] = list(self.active_ranks)
        data["old_to_new_rank"] = {str(key): value for key, value in self.old_to_new_rank.items()}
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "ForwardRecoveryPlan":
        values = dict(data)
        values["failed_ranks"] = tuple(int(rank) for rank in values["failed_ranks"])
        values["active_ranks"] = tuple(int(rank) for rank in values["active_ranks"])
        values["old_to_new_rank"] = {
            int(key): int(value) for key, value in values["old_to_new_rank"].items()
        }
        return cls(**values)


class HsdpControlPlane:
    """Out-of-band coordination that survives training process-group rebuilds."""

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        port: int | None = None,
        host: str | None = None,
        timeout_seconds: int = 300,
        store=None,
    ) -> None:
        self.rank = int(rank)
        self.world_size = int(world_size)
        if store is not None:
            self.store = store
            return

        import torch.distributed as dist

        if port is None:
            port = _env_int(
                "FTCCL_HSDP_CONTROL_PORT",
                _env_int("MASTER_PORT", 29500) + 1,
            )
        self.store = dist.TCPStore(
            host or os.environ.get("MASTER_ADDR", "127.0.0.1"),
            int(port),
            self.world_size,
            self.rank == 0,
            timedelta(seconds=timeout_seconds),
            wait_for_workers=True,
        )

    def publish_plan(self, plan: ForwardRecoveryPlan) -> None:
        self.store.set(self._plan_key(plan.generation), json.dumps(plan.to_dict()))
        self.store.set("hsdp_recovery/latest_plan_generation", str(plan.generation))

    def pending_plan_generation(self, current_generation: int) -> int | None:
        key = "hsdp_recovery/latest_plan_generation"
        if not self.store.check([key]):
            return None
        generation = int(self.store.get(key).decode("utf-8"))
        return generation if generation > int(current_generation) else None

    def publish_request_poll(self, poll_index: int, generation: int | None) -> None:
        value = 0 if generation is None else int(generation)
        self.store.set(f"hsdp_recovery/request_poll/{int(poll_index)}", str(value))

    def wait_request_poll(self, poll_index: int, current_generation: int) -> int | None:
        key = f"hsdp_recovery/request_poll/{int(poll_index)}"
        generation = int(self.store.get(key).decode("utf-8"))
        return generation if generation > int(current_generation) else None

    def wait_plan(self, generation: int) -> ForwardRecoveryPlan:
        payload = self.store.get(self._plan_key(generation)).decode("utf-8")
        return ForwardRecoveryPlan.from_dict(json.loads(payload))

    def barrier(self, key: str, participants: tuple[int, ...]) -> None:
        participants = tuple(participants)
        if self.rank not in participants:
            return
        arrived = self.store.add(f"{key}/arrived", 1)
        if arrived == len(participants):
            self.store.set(f"{key}/released", "1")
        self.store.get(f"{key}/released")

    def signal(self, key: str) -> None:
        self.store.set(key, "1")

    def wait_signal(self, key: str) -> None:
        self.store.get(key)

    @staticmethod
    def _plan_key(generation: int) -> str:
        return f"hsdp_recovery/{generation}/plan"

@dataclass(frozen=True)
class HsdpFailureEventPlan:
    generation: int
    logical_replica: int
    failed_ranks: tuple[int, ...]
    original_failed_ranks: tuple[int, ...]
    recovery_plan: ForwardRecoveryPlan



@dataclass(frozen=True)
class FcclReplicaAllReducePlan:
    generation: int
    parent_ranks: tuple[int, ...]
    survivor_ranks: tuple[int, ...]


def parse_failed_ranks(value) -> tuple[int, ...]:
    if value is None or value == "":
        return ()
    ranks = value if isinstance(value, (list, tuple, set)) else str(value).split(",")
    return tuple(sorted({int(rank) for rank in ranks if str(rank).strip()}))


def resolve_hsdp_replica_failure_choice(
    *,
    world_size: int,
    logical_replica: int,
    tensor_model_parallel_size: int = 1,
    pipeline_model_parallel_size: int = 1,
    context_parallel_size: int = 1,
    expert_model_parallel_size: int = 1,
    expert_tensor_parallel_size: int | None = None,
    num_distributed_optimizer_instances: int = 1,
    use_tp_pp_dp_mapping: bool = False,
    replica_closure_mode: str | None = None,
) -> HsdpReplicaChoice:
    from types import SimpleNamespace

    args = SimpleNamespace(
        world_size=world_size,
        tensor_model_parallel_size=tensor_model_parallel_size,
        pipeline_model_parallel_size=pipeline_model_parallel_size,
        context_parallel_size=context_parallel_size,
        expert_model_parallel_size=expert_model_parallel_size,
        expert_tensor_parallel_size=expert_tensor_parallel_size,
        num_distributed_optimizer_instances=num_distributed_optimizer_instances,
        use_tp_pp_dp_mapping=use_tp_pp_dp_mapping,
    )
    return _resolve_hsdp_replica_choice(
        args,
        {
            "world_size": world_size,
            "requested_replica": logical_replica,
            "closure_mode": replica_closure_mode,
            "closure_mode_explicit": replica_closure_mode is not None,
        },
    )


def build_forward_recovery_plan(
    *,
    generation: int,
    world_size: int,
    failed_ranks,
    tensor_model_parallel_size: int = 1,
    pipeline_model_parallel_size: int = 1,
    context_parallel_size: int = 1,
    expert_model_parallel_size: int = 1,
    expert_tensor_parallel_size: int | None = None,
    num_distributed_optimizer_instances: int = 1,
    use_tp_pp_dp_mapping: bool = False,
) -> ForwardRecoveryPlan:
    failed = parse_failed_ranks(failed_ranks)
    if not failed:
        raise ValueError("forward recovery requires at least one failed rank")
    if any(rank < 0 or rank >= world_size for rank in failed):
        raise ValueError(f"failed ranks {failed} must be within world_size={world_size}")
    if 0 in failed:
        raise ValueError("forward recovery keeps rank 0 alive as the control-plane owner")
    effective_expert_tp = expert_tensor_parallel_size or tensor_model_parallel_size
    old_dp, old_expert_dp, dense_replicas, expert_replicas = _topology_replicas(
        world_size=world_size,
        tp=tensor_model_parallel_size,
        pp=pipeline_model_parallel_size,
        cp=context_parallel_size,
        ep=expert_model_parallel_size,
        expert_tp=effective_expert_tp,
        num_instances=num_distributed_optimizer_instances,
        use_tp_pp_dp_mapping=use_tp_pp_dp_mapping,
    )
    active = tuple(rank for rank in range(world_size) if rank not in failed)
    dense_mp = _model_parallel_size(
        tensor_model_parallel_size,
        pipeline_model_parallel_size,
        context_parallel_size,
    )
    expert_mp = _expert_model_parallel_size(
        effective_expert_tp,
        pipeline_model_parallel_size,
        expert_model_parallel_size,
    )
    if not active or len(active) % dense_mp:
        raise ValueError("active world size is not divisible by TP*PP*CP")
    if expert_model_parallel_size > 1 and len(active) % expert_mp:
        raise ValueError("active world size is not divisible by expert_TP*PP*EP")
    new_dp = len(active) // dense_mp
    inner = old_dp * context_parallel_size
    new_instances = 1
    if num_distributed_optimizer_instances > 1:
        closure = _closed_ranks(failed, (dense_replicas, expert_replicas))
        if closure != failed:
            raise ValueError(
                f"failed ranks split dense/expert replicas; failed={failed}, minimal_closure={closure}"
            )
        inner //= num_distributed_optimizer_instances
        if (new_dp * context_parallel_size) % inner:
            raise ValueError("active HSDP data-parallel size is not divisible by original inner size")
        new_instances = (new_dp * context_parallel_size) // inner
        if expert_model_parallel_size > 1:
            expert_inner = old_expert_dp // num_distributed_optimizer_instances
            new_expert_dp = len(active) // expert_mp
            if new_expert_dp % expert_inner:
                raise ValueError("active expert data-parallel size is not divisible by original inner size")
            if new_expert_dp // expert_inner != new_instances:
                raise ValueError("dense and expert HSDP replicas shrink to different outer sizes")
    return ForwardRecoveryPlan(
        generation=generation,
        old_world_size=world_size,
        failed_ranks=failed,
        active_ranks=active,
        old_to_new_rank={old_rank: new_rank for new_rank, old_rank in enumerate(active)},
        tensor_model_parallel_size=tensor_model_parallel_size,
        pipeline_model_parallel_size=pipeline_model_parallel_size,
        context_parallel_size=context_parallel_size,
        expert_model_parallel_size=expert_model_parallel_size,
        old_data_parallel_size=old_dp,
        new_data_parallel_size=new_dp,
        old_num_distributed_optimizer_instances=num_distributed_optimizer_instances,
        new_num_distributed_optimizer_instances=new_instances,
        intra_partial_data_parallel_size=inner,
    )


def _random_hsdp_failure_choice(
    args,
    *,
    generation: int,
    world_size: int,
    num_instances: int,
    replica_closure_mode: str | None,
    rng,
):
    tp = int(args.tensor_model_parallel_size)
    pp = int(args.pipeline_model_parallel_size)
    cp = int(args.context_parallel_size)
    ep = int(args.expert_model_parallel_size)
    expert_tp = int(getattr(args, "expert_tensor_parallel_size", None) or tp)
    use_mapping = bool(args.use_tp_pp_dp_mapping)
    _, _, dense_replicas, expert_replicas = _topology_replicas(
        world_size=world_size,
        tp=tp,
        pp=pp,
        cp=cp,
        ep=ep,
        expert_tp=expert_tp,
        num_instances=num_instances,
        use_tp_pp_dp_mapping=use_mapping,
    )
    mode = _normalize_closure_mode(
        ep=ep,
        mode=replica_closure_mode,
        explicit=replica_closure_mode is not None,
    )
    components = _replica_components((dense_replicas, expert_replicas))
    candidate_ids = list(range(len(dense_replicas)))
    rng.shuffle(candidate_ids)
    for logical_replica in candidate_ids:
        requested_ranks = dense_replicas[logical_replica]
        failed = set()
        for rank in requested_ranks:
            failed.update(components.get(rank, (rank,)))
        closure = tuple(sorted(failed))
        if mode == "strict" and closure != requested_ranks:
            continue
        failed_ranks = closure if mode == "expand" else requested_ranks
        if 0 in failed_ranks:
            continue
        choice = HsdpReplicaChoice(
            logical_replica,
            requested_ranks,
            failed_ranks,
            closure,
            dense_replicas,
            expert_replicas if ep > 1 else (),
            mode,
        )
        try:
            plan = build_forward_recovery_plan(
                generation=generation,
                world_size=world_size,
                failed_ranks=failed_ranks,
                tensor_model_parallel_size=tp,
                pipeline_model_parallel_size=pp,
                context_parallel_size=cp,
                expert_model_parallel_size=ep,
                expert_tensor_parallel_size=expert_tp,
                num_distributed_optimizer_instances=num_instances,
                use_tp_pp_dp_mapping=use_mapping,
            )
        except ValueError:
            continue
        return choice, plan
    raise ValueError(
        f"forward recovery cannot schedule event {generation}: "
        "no removable HSDP replica remains"
    )


def build_hsdp_failure_sequence(
    args,
    requested_replicas,
    *,
    replica_closure_mode: str | None = None,
    rng=None,
) -> tuple[HsdpFailureEventPlan, ...]:
    world_size = int(args.world_size)
    num_instances = int(args.num_distributed_optimizer_instances)
    current_to_original = tuple(range(world_size))
    events = []
    rng = rng or random.SystemRandom()

    for generation, logical_replica in enumerate(requested_replicas, start=1):
        if str(logical_replica).lower() == "random":
            choice, plan = _random_hsdp_failure_choice(
                args,
                generation=generation,
                world_size=world_size,
                num_instances=num_instances,
                replica_closure_mode=replica_closure_mode,
                rng=rng,
            )
        else:
            choice = resolve_hsdp_replica_failure_choice(
                world_size=world_size,
                logical_replica=int(logical_replica),
                tensor_model_parallel_size=int(args.tensor_model_parallel_size),
                pipeline_model_parallel_size=int(args.pipeline_model_parallel_size),
                context_parallel_size=int(args.context_parallel_size),
                expert_model_parallel_size=int(args.expert_model_parallel_size),
                expert_tensor_parallel_size=getattr(args, "expert_tensor_parallel_size", None),
                num_distributed_optimizer_instances=num_instances,
                use_tp_pp_dp_mapping=bool(args.use_tp_pp_dp_mapping),
                replica_closure_mode=replica_closure_mode,
            )
            plan = build_forward_recovery_plan(
                generation=generation,
                world_size=world_size,
                failed_ranks=choice.failed_ranks,
                tensor_model_parallel_size=int(args.tensor_model_parallel_size),
                pipeline_model_parallel_size=int(args.pipeline_model_parallel_size),
                context_parallel_size=int(args.context_parallel_size),
                expert_model_parallel_size=int(args.expert_model_parallel_size),
                expert_tensor_parallel_size=getattr(args, "expert_tensor_parallel_size", None),
                num_distributed_optimizer_instances=num_instances,
                use_tp_pp_dp_mapping=bool(args.use_tp_pp_dp_mapping),
            )
        original_failed_ranks = tuple(
            current_to_original[rank] for rank in choice.failed_ranks
        )
        events.append(
            HsdpFailureEventPlan(
                generation=generation,
                logical_replica=choice.logical_replica,
                failed_ranks=choice.failed_ranks,
                original_failed_ranks=original_failed_ranks,
                recovery_plan=plan,
            )
        )
        current_to_original = tuple(
            current_to_original[rank] for rank in plan.active_ranks
        )
        world_size = plan.new_world_size
        num_instances = plan.new_num_distributed_optimizer_instances

    return tuple(events)


def build_fccl_replica_all_reduce_plan(
    plan: ForwardRecoveryPlan,
    *,
    parent_ranks: Sequence[int],
) -> FcclReplicaAllReducePlan | None:
    parent = tuple(int(rank) for rank in parent_ranks)
    if not parent:
        raise ValueError("HSDP outer group cannot be empty")
    if len(set(parent)) != len(parent):
        raise ValueError("HSDP outer group contains duplicate ranks")
    if any(rank < 0 or rank >= plan.old_world_size for rank in parent):
        raise ValueError("HSDP outer group contains a rank outside the current world")

    failed = set(plan.failed_ranks)
    if failed.isdisjoint(parent):
        return None
    survivors = tuple(
        local_rank
        for local_rank, global_rank_value in enumerate(parent)
        if global_rank_value not in failed
    )
    if not survivors:
        raise ValueError("forward recovery cannot remove every rank in an HSDP outer group")
    return FcclReplicaAllReducePlan(plan.generation, parent, survivors)


def build_fccl_replica_all_reduce_plans(
    plan: ForwardRecoveryPlan,
    *,
    use_tp_pp_dp_mapping: bool = False,
) -> tuple[FcclReplicaAllReducePlan, ...]:
    plans = [
        FcclReplicaAllReducePlan(
            generation=plan.generation,
            parent_ranks=tuple(range(plan.old_world_size)),
            survivor_ranks=plan.active_ranks,
        )
    ]
    if plan.old_num_distributed_optimizer_instances <= 1:
        return tuple(plans)
    order = _rank_generator_order(use_tp_pp_dp_mapping)
    groups = _rank_generator_groups(
        tp=plan.tensor_model_parallel_size,
        ep=1,
        dp=plan.old_data_parallel_size,
        pp=plan.pipeline_model_parallel_size,
        cp=plan.context_parallel_size,
        order=order,
        token="dp-cp",
    )
    failed = set(plan.failed_ranks)
    seen = {(plans[0].parent_ranks, plans[0].survivor_ranks)}
    for ranks in groups:
        for offset in range(plan.intra_partial_data_parallel_size):
            parent = tuple(
                ranks[index * plan.intra_partial_data_parallel_size + offset]
                for index in range(plan.old_num_distributed_optimizer_instances)
            )
            survivors = tuple(
                local_rank
                for local_rank, global_rank_value in enumerate(parent)
                if global_rank_value not in failed
            )
            key = (parent, survivors)
            if len(survivors) == len(parent) or key in seen:
                continue
            if not survivors:
                raise ValueError("forward recovery cannot remove every rank in an HSDP outer group")
            seen.add(key)
            plans.append(FcclReplicaAllReducePlan(plan.generation, parent, survivors))
    return tuple(plans)


def _clone_to_cpu(value):
    import torch

    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _clone_to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone_to_cpu(item) for item in value)
    return value


@dataclass
class SavedDTensorShard:
    local_tensor: object
    offsets: tuple[int, ...] | None
    sizes: tuple[int, ...] | None
    shape: tuple[int, ...]
    stride: tuple[int, ...]


def _snapshot_model_on_device():
    import os

    return os.environ.get("FTCCL_HSDP_SNAPSHOT_DEVICE", "cpu").strip().lower() == "device"


def _snapshot_copy_chunk_numel(tensor):
    import os

    chunk_mb = int(os.environ.get("FTCCL_HSDP_SNAPSHOT_CHUNK_MB", "256"))
    chunk_bytes = max(1, chunk_mb) * 1024 * 1024
    return max(1, chunk_bytes // max(1, tensor.element_size()))


def _tensor_storage_nbytes(tensor):
    try:
        return int(tensor.untyped_storage().nbytes())
    except Exception:
        try:
            return int(tensor.storage().nbytes())
        except Exception:
            return None


def _clone_model_tensor_for_snapshot(value):
    detached = value.detach()
    if _snapshot_model_on_device():
        source = detached.contiguous()
        storage_nbytes = _tensor_storage_nbytes(source)
        if source.numel() == 0 or storage_nbytes == 0:
            return source
        clone = source.new_empty(source.shape)
        source_flat = source.view(-1)
        clone_flat = clone.view(-1)
        chunk = _snapshot_copy_chunk_numel(source)
        for start in range(0, source_flat.numel(), chunk):
            end = min(start + chunk, source_flat.numel())
            clone_flat[start:end].copy_(source_flat[start:end])
        return clone
    return detached.cpu().clone()


def _clone_model_value_to_cpu(value):
    import torch

    to_local = getattr(value, "to_local", None)
    if callable(to_local):
        local = _clone_model_tensor_for_snapshot(to_local())
        metadata = _single_dtensor_chunk_metadata(value)
        offsets = metadata[0] if metadata is not None else None
        sizes = metadata[1] if metadata is not None else None
        return SavedDTensorShard(
            local_tensor=local,
            offsets=offsets,
            sizes=sizes,
            shape=tuple(int(size) for size in getattr(value, "shape", ())),
            stride=tuple(int(stride) for stride in value.stride()),
        )
    if torch.is_tensor(value):
        return _clone_model_tensor_for_snapshot(value)
    if isinstance(value, dict):
        return {key: _clone_model_value_to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone_model_value_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone_model_value_to_cpu(item) for item in value)
    return value


def _unwrap_model_chunks(model):
    try:
        from megatron.core.utils import unwrap_model

        unwrapped = unwrap_model(model)
    except Exception:
        unwrapped = model
    return unwrapped if isinstance(unwrapped, list) else [unwrapped]


def _prepare_megatron_fsdp_state(model):
    for chunk in model if isinstance(model, list) else [model]:
        if getattr(getattr(chunk, "ddp_config", None), "use_megatron_fsdp", False):
            # Float16Module.state_dict skips FSDP's pre-hook. Expose FP32
            # optimizer/main-weight shards before capturing or restoring them.
            chunk.module._replace_param_with_distributed_if_needed()


def _align_state_dict_keys(state_dict, target_state_dict):
    if state_dict.keys() == target_state_dict.keys():
        return state_dict
    aligned = {}
    for target_key in target_state_dict:
        candidates = (target_key, target_key[7:]) if target_key.startswith("module.") else (target_key, f"module.{target_key}")
        source_key = next((key for key in candidates if key in state_dict), None)
        if source_key is None:
            raise RuntimeError(f"cannot align model state key {target_key!r}")
        aligned[target_key] = state_dict[source_key]
    return aligned


def _retarget_dtensor_state_dict(state_dict, target_state_dict):
    try:
        from torch.distributed.tensor import DTensor, distribute_tensor
    except ImportError:
        return state_dict

    retargeted = {}
    for key, value in state_dict.items():
        target = target_state_dict.get(key)
        target_data = getattr(target, "data", None)
        if not isinstance(target, DTensor) and isinstance(target_data, DTensor):
            target = target_data
        to_local = getattr(value, "to_local", None)
        target_to_local = getattr(target, "to_local", None)
        if not callable(target_to_local):
            retargeted[key] = value
            continue

        local_value = to_local() if callable(to_local) else value
        target_local = target_to_local()
        if tuple(local_value.shape) != tuple(target_local.shape):
            if not callable(to_local) and tuple(value.shape) == tuple(target.shape):
                uneven_value = _retarget_full_tensor_to_uneven_dtensor(
                    value,
                    target,
                    target_local,
                    DTensor,
                )
                if uneven_value is not None:
                    retargeted[key] = uneven_value
                else:
                    retargeted[key] = distribute_tensor(
                        value.to(device=target_local.device),
                        device_mesh=target.device_mesh,
                        placements=target.placements,
                    )
                continue
            raise RuntimeError(
                "cannot retarget DTensor state across forward recovery: "
                f"{key} local shape {tuple(local_value.shape)} -> "
                f"{tuple(target_local.shape)}"
            )
        retargeted[key] = DTensor.from_local(
            local_value.to(device=target_local.device),
            device_mesh=target.device_mesh,
            placements=target.placements,
            run_check=False,
            shape=target.shape,
            stride=tuple(target.stride()),
        )
    return retargeted


def _retarget_full_tensor_to_uneven_dtensor(value, target, target_local, DTensor):
    try:
        from megatron.core.distributed.fsdp.src.megatron_fsdp.uneven_dtensor import (
            update_uneven_dtensor_chunk_metadata,
        )
    except Exception:
        return None

    try:
        update_uneven_dtensor_chunk_metadata(target)
        chunk_list_fn = getattr(target, "__create_chunk_list__", None)
        if not callable(chunk_list_fn):
            local_tensor = getattr(target, "_local_tensor", None)
            chunk_list_fn = getattr(local_tensor, "__create_chunk_list__", None)
        if not callable(chunk_list_fn):
            return None
        chunk_list = chunk_list_fn()
        if len(chunk_list) != 1:
            return None
        metadata = chunk_list[0]
        offsets = tuple(int(offset) for offset in metadata.offsets)
        sizes = tuple(int(size) for size in metadata.sizes)
        if len(offsets) != value.dim() or len(sizes) != value.dim():
            return None
        slices = tuple(slice(offset, offset + size) for offset, size in zip(offsets, sizes))
        local_value = value.to(device=target_local.device)[slices].contiguous()
        if tuple(local_value.shape) != tuple(target_local.shape):
            return None
        retargeted = DTensor.from_local(
            local_value,
            device_mesh=target.device_mesh,
            placements=target.placements,
            run_check=False,
            shape=target.shape,
            stride=tuple(target.stride()),
        )
        update_uneven_dtensor_chunk_metadata(retargeted)
        return retargeted
    except Exception:
        return None


def _single_dtensor_chunk_metadata(value):
    try:
        from megatron.core.distributed.fsdp.src.megatron_fsdp.uneven_dtensor import (
            update_uneven_dtensor_chunk_metadata,
        )
    except Exception:
        return None

    try:
        update_uneven_dtensor_chunk_metadata(value)
        chunk_list_fn = getattr(value, "__create_chunk_list__", None)
        if not callable(chunk_list_fn):
            local_tensor = getattr(value, "_local_tensor", None)
            chunk_list_fn = getattr(local_tensor, "__create_chunk_list__", None)
        if not callable(chunk_list_fn):
            return None
        chunk_list = chunk_list_fn()
        if len(chunk_list) != 1:
            return None
        metadata = chunk_list[0]
        offsets = tuple(int(offset) for offset in metadata.offsets)
        sizes = tuple(int(size) for size in metadata.sizes)
        return offsets, sizes
    except Exception:
        return None


def _retarget_saved_dtensor_local_shard(saved_value, target_value, target_local):
    if isinstance(saved_value, SavedDTensorShard):
        saved_local = saved_value.local_tensor
        saved_metadata = (
            (saved_value.offsets, saved_value.sizes)
            if saved_value.offsets is not None and saved_value.sizes is not None
            else None
        )
        if tuple(saved_local.shape) == tuple(target_local.shape):
            return saved_local
        return _redistribute_saved_dtensor_shard(saved_value, target_value, target_local)

    saved_local = _dtensor_local_tensor(saved_value)
    if saved_local is None:
        return None
    saved_metadata = _single_dtensor_chunk_metadata(saved_value)
    target_metadata = _single_dtensor_chunk_metadata(target_value)
    if target_metadata is None:
        return None
    target_offsets, target_sizes = target_metadata
    if len(target_offsets) != saved_local.dim():
        return None

    candidates = []
    if saved_metadata is not None:
        candidates.append(saved_metadata)
    candidates.append(
        (
            tuple(0 for _ in range(saved_local.dim())),
            tuple(int(size) for size in saved_local.shape),
        )
    )

    for saved_offsets, saved_sizes in candidates:
        if len(saved_offsets) != saved_local.dim():
            continue
        slices = []
        for saved_offset, saved_size, target_offset, target_size in zip(
            saved_offsets, saved_sizes, target_offsets, target_sizes
        ):
            relative_start = target_offset - saved_offset
            relative_end = relative_start + target_size
            if relative_start < 0 or relative_end > saved_size:
                break
            slices.append(slice(relative_start, relative_end))
        else:
            local_value = saved_local[tuple(slices)].contiguous()
            if tuple(local_value.shape) == tuple(target_local.shape):
                return local_value
    return None


def _intersect_chunks(source_offsets, source_sizes, target_offsets, target_sizes):
    source_slices = []
    target_slices = []
    for source_offset, source_size, target_offset, target_size in zip(
        source_offsets, source_sizes, target_offsets, target_sizes
    ):
        start = max(source_offset, target_offset)
        stop = min(source_offset + source_size, target_offset + target_size)
        if start >= stop:
            return None
        source_slices.append(slice(start - source_offset, stop - source_offset))
        target_slices.append(slice(start - target_offset, stop - target_offset))
    return tuple(source_slices), tuple(target_slices)


def _redistribute_saved_dtensor_shard(saved_value, target_value, target_local):
    import torch
    import torch.distributed as dist

    target_metadata = _single_dtensor_chunk_metadata(target_value)
    if target_metadata is None:
        return None
    target_offsets, target_sizes = target_metadata
    if len(target_offsets) != len(target_sizes):
        return None

    local_payload = {
        "offsets": saved_value.offsets,
        "sizes": saved_value.sizes,
        "local": saved_value.local_tensor,
    }
    gathered = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(gathered, local_payload)

    output = torch.empty(
        tuple(target_local.shape),
        dtype=target_local.dtype,
        device="cpu",
    )
    output.zero_()
    wrote = False
    for payload in gathered:
        if not payload:
            continue
        source_offsets = payload.get("offsets")
        source_sizes = payload.get("sizes")
        source_local = payload.get("local")
        if source_offsets is None or source_sizes is None or source_local is None:
            continue
        intersection = _intersect_chunks(
            tuple(int(value) for value in source_offsets),
            tuple(int(value) for value in source_sizes),
            target_offsets,
            target_sizes,
        )
        if intersection is None:
            continue
        source_slices, target_slices = intersection
        output[target_slices].copy_(source_local[source_slices].to(dtype=output.dtype))
        wrote = True

    if not wrote and target_local.numel() != 0:
        return None
    return output


def _retarget_saved_tensor_shard(saved_value, target_value, target_local):
    import torch

    if not torch.is_tensor(saved_value):
        return None
    target_metadata = _single_dtensor_chunk_metadata(target_value)
    if target_metadata is None:
        return None
    target_offsets, target_sizes = target_metadata
    target_shape = tuple(int(size) for size in getattr(target_value, "shape", ()))
    saved_shape = tuple(int(size) for size in saved_value.shape)
    if len(target_offsets) != len(saved_shape) or len(target_shape) != len(saved_shape):
        return None

    slices = []
    for target_offset, target_size, global_size, saved_size in zip(
        target_offsets, target_sizes, target_shape, saved_shape
    ):
        if saved_size == global_size:
            saved_offset = 0
        elif saved_size < global_size:
            saved_offset = min(
                (int(target_offset) // int(saved_size)) * int(saved_size),
                int(global_size) - int(saved_size),
            )
        else:
            return None
        relative_start = int(target_offset) - saved_offset
        relative_end = relative_start + int(target_size)
        if relative_start < 0 or relative_end > int(saved_size):
            return None
        slices.append(slice(relative_start, relative_end))

    local_value = saved_value[tuple(slices)].contiguous()
    if tuple(local_value.shape) != tuple(target_local.shape):
        return None
    return local_value


def _is_zero_storage_view_error(exc: BaseException) -> bool:
    message = str(exc)
    return "setStorage" in message and "storage of size 0" in message


def _valid_local_tensor_or_none(local):
    if local is None:
        return None
    try:
        if _tensor_storage_nbytes(local) == 0:
            return None
        return local
    except RuntimeError as exc:
        if _is_zero_storage_view_error(exc):
            return None
        raise


def _dtensor_local_tensor(value):
    if isinstance(value, SavedDTensorShard):
        return _valid_local_tensor_or_none(value.local_tensor)
    try:
        local = getattr(value, "_local_tensor", None)
        if local is not None:
            return _valid_local_tensor_or_none(local)
        to_local = getattr(value, "to_local", None)
        return _valid_local_tensor_or_none(to_local()) if callable(to_local) else None
    except RuntimeError as exc:
        if _is_zero_storage_view_error(exc):
            return None
        raise


def _copy_tensor_chunked_(target, source) -> None:
    if target.numel() == 0 or _tensor_storage_nbytes(target) == 0:
        return
    if target.numel() != source.numel():
        raise RuntimeError(
            "cannot chunk-copy tensor with different numel: "
            f"{source.numel()} -> {target.numel()}"
        )
    if not target.is_contiguous():
        target.copy_(source.to(device=target.device, dtype=target.dtype))
        return
    target_flat = target.view(-1)
    source_flat = source.reshape(-1)
    chunk = _snapshot_copy_chunk_numel(target)
    for start in range(0, target_flat.numel(), chunk):
        end = min(start + chunk, target_flat.numel())
        target_flat[start:end].copy_(
            source_flat[start:end].to(device=target.device, dtype=target.dtype)
        )


def _log_dtensor_restore_mismatch(key, saved_value, target_value, target_local) -> None:
    if "embedding.word_embeddings.weight" not in key:
        return
    saved_local = _dtensor_local_tensor(saved_value)
    target_metadata = _single_dtensor_chunk_metadata(target_value)
    saved_metadata = None
    if isinstance(saved_value, SavedDTensorShard):
        saved_metadata = (saved_value.offsets, saved_value.sizes)
    else:
        saved_metadata = _single_dtensor_chunk_metadata(saved_value)
    log(
        "restore model DTensor mismatch detail "
        f"key={key} "
        f"saved_type={type(saved_value).__name__} "
        f"saved_shape={getattr(saved_value, 'shape', None)} "
        f"saved_local_shape={tuple(saved_local.shape) if saved_local is not None else None} "
        f"saved_metadata={saved_metadata} "
        f"target_shape={tuple(getattr(target_value, 'shape', ())) if hasattr(target_value, 'shape') else None} "
        f"target_local_shape={tuple(target_local.shape)} "
        f"target_metadata={target_metadata}"
    )


def _copy_state_value_into_target(key, saved_value, target_value) -> None:
    import torch

    if key.endswith("._extra_state") and not torch.is_tensor(target_value) and _dtensor_local_tensor(target_value) is None:
        return

    if key.endswith("linear_fc1.layer_norm_weight"):
        saved_local_probe = _dtensor_local_tensor(saved_value)
        target_probe = target_value
        target_data_probe = getattr(target_value, "data", None)
        if target_data_probe is not None and callable(getattr(target_data_probe, "to_local", None)):
            target_probe = target_data_probe
        target_local_probe = _dtensor_local_tensor(target_probe)
        log(
            "restore model key probe "
            f"{key} saved={type(saved_value).__module__}.{type(saved_value).__name__} "
            f"saved_shape={tuple(getattr(saved_value, 'shape', ())) if hasattr(saved_value, 'shape') else None} "
            f"saved_device={getattr(saved_value, 'device', None)} "
            f"saved_local_shape={tuple(getattr(saved_local_probe, 'shape', ())) if saved_local_probe is not None else None} "
            f"saved_local_device={getattr(saved_local_probe, 'device', None) if saved_local_probe is not None else None} "
            f"target={type(target_value).__module__}.{type(target_value).__name__} "
            f"target_shape={tuple(getattr(target_value, 'shape', ())) if hasattr(target_value, 'shape') else None} "
            f"target_device={getattr(target_value, 'device', None)} "
            f"target_local_shape={tuple(getattr(target_local_probe, 'shape', ())) if target_local_probe is not None else None} "
            f"target_local_device={getattr(target_local_probe, 'device', None) if target_local_probe is not None else None}"
        )

    target_data = getattr(target_value, "data", None)
    if target_data is not None and callable(getattr(target_data, "to_local", None)):
        target_value = target_data

    target_local = _dtensor_local_tensor(target_value)
    if target_local is None and callable(getattr(target_value, "to_local", None)):
        return
    if target_local is not None:
        if target_local.numel() == 0 or _tensor_storage_nbytes(target_local) == 0:
            return
        saved_local = _dtensor_local_tensor(saved_value)
        if saved_local is None:
            if tuple(getattr(saved_value, "shape", ())) == tuple(getattr(target_value, "shape", ())) and tuple(saved_value.shape) != tuple(target_local.shape):
                try:
                    from torch.distributed.tensor import DTensor

                    retargeted = _retarget_full_tensor_to_uneven_dtensor(
                        saved_value,
                        target_value,
                        target_local,
                        DTensor,
                    )
                except Exception:
                    retargeted = None
                if retargeted is not None:
                    saved_local = _dtensor_local_tensor(retargeted)
            if saved_local is None:
                saved_local = saved_value
        if tuple(saved_local.shape) != tuple(target_local.shape):
            retargeted_local = _retarget_saved_dtensor_local_shard(
                saved_value, target_value, target_local
            )
            if retargeted_local is None:
                retargeted_local = _retarget_saved_tensor_shard(
                    saved_value, target_value, target_local
                )
            if retargeted_local is not None:
                saved_local = retargeted_local
        if tuple(saved_local.shape) != tuple(target_local.shape):
            _log_dtensor_restore_mismatch(key, saved_value, target_value, target_local)
            raise RuntimeError(
                "cannot restore model DTensor local shard across forward recovery: "
                f"{key} local shape {tuple(saved_local.shape)} -> {tuple(target_local.shape)}"
            )
        with torch.no_grad():
            _copy_tensor_chunked_(target_local, saved_local)
        return

    saved_local = _dtensor_local_tensor(saved_value)
    if saved_local is None:
        saved_local = saved_value
    if not torch.is_tensor(target_value):
        raise RuntimeError(f"cannot restore non-tensor model state value {key!r}")
    if tuple(saved_local.shape) != tuple(target_value.shape):
        raise RuntimeError(
            "cannot restore model tensor across forward recovery: "
            f"{key} shape {tuple(saved_local.shape)} -> {tuple(target_value.shape)}"
        )
    with torch.no_grad():
        _copy_tensor_chunked_(target_value, saved_local)


def _copy_model_state_dict_into_target(target, state_dict, target_state_dict) -> None:
    aligned_state_dict = _align_state_dict_keys(state_dict, target_state_dict)
    for key, target_value in target_state_dict.items():
        log(f"restore model key {key} begin")
        try:
            _copy_state_value_into_target(key, aligned_state_dict[key], target_value)
        except RuntimeError as exc:
            if _is_zero_storage_view_error(exc):
                log(f"restore model key {key} skipped zero-storage local shard")
                continue
            raise
        log(f"restore model key {key} done")


def _load_model_chunk_state_dict(model_chunk, state_dict) -> None:
    targets = []
    inner_module = getattr(model_chunk, "module", None)
    if inner_module is not None and hasattr(inner_module, "state_dict"):
        targets.append(inner_module)
    targets.append(model_chunk)

    errors = []
    for target in targets:
        target_state_dict = target.state_dict()
        try:
            _copy_model_state_dict_into_target(target, state_dict, target_state_dict)
            return
        except RuntimeError as exc:
            errors.append(str(exc))
            continue

    raise RuntimeError("; ".join(errors))


def _capture_optimizer_state(optimizer):
    if optimizer is None:
        return None
    chained_optimizers = getattr(optimizer, "chained_optimizers", None)
    if chained_optimizers:
        states = [_capture_optimizer_state(child) for child in chained_optimizers]
        return states[0] if len(states) == 1 else states
    ddp_config = getattr(optimizer, "ddp_config", None)
    if getattr(ddp_config, "use_megatron_fsdp", False):
        inner = getattr(optimizer, "optimizer", None)
        return _clone_to_cpu(inner.state_dict()) if inner is not None else None
    return _clone_to_cpu(optimizer.state_dict())


def _retarget_optimizer_state_dict(optimizer_state, inner_optimizer):
    saved_groups = optimizer_state.get("param_groups", ())
    current_groups = getattr(inner_optimizer, "param_groups", ())
    if len(saved_groups) != len(current_groups):
        raise RuntimeError(
            "optimizer parameter group count changed across forward recovery: "
            f"{len(saved_groups)} -> {len(current_groups)}"
        )

    target_params = {}
    for saved_group, current_group in zip(saved_groups, current_groups):
        saved_params = saved_group.get("params", ())
        current_params = current_group.get("params", ())
        if len(saved_params) != len(current_params):
            raise RuntimeError(
                "optimizer parameter count changed across forward recovery: "
                f"{len(saved_params)} -> {len(current_params)}"
            )
        target_params.update(zip(saved_params, current_params))

    is_te_fused_adam = (
        inner_optimizer.__class__.__name__ == "FusedAdam"
        and "transformer_engine" in inner_optimizer.__class__.__module__
    )

    retargeted_state = {}
    for param_id, param_state in optimizer_state.get("state", {}).items():
        target = target_params.get(param_id)
        if target is None:
            raise RuntimeError(
                "optimizer state parameter is missing after forward recovery: "
                f"{param_id}"
            )
        if is_te_fused_adam:
            retargeted_state[param_id] = {
                name: value.to_local() if callable(getattr(value, "to_local", None)) else value
                for name, value in param_state.items()
            }
        else:
            retargeted_state[param_id] = _retarget_dtensor_state_dict(
                param_state,
                {name: target for name in param_state if name != "step"},
            )

    retargeted = dict(optimizer_state)
    retargeted["state"] = retargeted_state
    return retargeted


def _prepare_optimizer_state(optimizer, optimizer_state):
    chained_optimizers = getattr(optimizer, "chained_optimizers", None)
    if chained_optimizers:
        if len(chained_optimizers) == 1:
            return _prepare_optimizer_state(chained_optimizers[0], optimizer_state)
        if not isinstance(optimizer_state, (list, tuple)) or len(optimizer_state) != len(
            chained_optimizers
        ):
            raise RuntimeError(
                "chained optimizer count changed across forward recovery"
            )
        return [
            _prepare_optimizer_state(child, child_state)
            for child, child_state in zip(chained_optimizers, optimizer_state)
        ]

    ddp_config = getattr(optimizer, "ddp_config", None)
    if getattr(ddp_config, "use_megatron_fsdp", False):
        inner = getattr(optimizer, "optimizer", None)
        if inner is None:
            raise RuntimeError("Megatron-FSDP optimizer wrapper has no inner optimizer")
        return _retarget_optimizer_state_dict(optimizer_state, inner)
    return optimizer_state


def _restore_optimizer_state(optimizer, optimizer_state) -> None:
    optimizer.load_state_dict(_prepare_optimizer_state(optimizer, optimizer_state))


@dataclass
class InMemoryTrainingState:
    iteration: int
    consumed_train_samples: int
    num_floating_point_operations_so_far: float
    model_state_dicts: list[dict]
    optimizer_state_dict: dict | list | None
    opt_param_scheduler_state_dict: dict | None
    cpu_rng_state: object
    cuda_rng_state: object | None

    @classmethod
    def capture(
        cls,
        *,
        iteration,
        consumed_train_samples,
        num_floating_point_operations_so_far,
        model,
        optimizer,
        opt_param_scheduler,
    ):
        import torch

        _prepare_megatron_fsdp_state(model)
        cuda_rng = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
        return cls(
            iteration=int(iteration),
            consumed_train_samples=int(consumed_train_samples),
            num_floating_point_operations_so_far=float(num_floating_point_operations_so_far),
            model_state_dicts=[
                _clone_model_value_to_cpu(chunk.state_dict())
                for chunk in _unwrap_model_chunks(model)
            ],
            optimizer_state_dict=_capture_optimizer_state(optimizer),
            opt_param_scheduler_state_dict=(
                _clone_to_cpu(opt_param_scheduler.state_dict()) if opt_param_scheduler is not None else None
            ),
            cpu_rng_state=torch.get_rng_state().clone(),
            cuda_rng_state=cuda_rng.cpu().clone() if cuda_rng is not None else None,
        )

    def restore(self, *, args, model, optimizer, opt_param_scheduler) -> None:
        import torch

        _prepare_megatron_fsdp_state(model)
        chunks = _unwrap_model_chunks(model)
        if len(chunks) != len(self.model_state_dicts):
            raise ValueError("model chunk count changed across forward recovery")
        for index, (chunk, saved) in enumerate(zip(chunks, self.model_state_dicts)):
            log(f"restore model chunk {index} begin")
            _load_model_chunk_state_dict(chunk, saved)
            log(f"restore model chunk {index} done")
        if optimizer is not None and self.optimizer_state_dict is not None:
            log("restore optimizer begin")
            _restore_optimizer_state(optimizer, self.optimizer_state_dict)
            log("restore optimizer done")
        if opt_param_scheduler is not None and self.opt_param_scheduler_state_dict is not None:
            log("restore scheduler begin")
            scheduler_state = dict(self.opt_param_scheduler_state_dict)
            for key in ("lr_warmup_steps", "lr_decay_steps", "wd_incr_steps"):
                if hasattr(opt_param_scheduler, key):
                    scheduler_state[key] = getattr(opt_param_scheduler, key)
            opt_param_scheduler.load_state_dict(scheduler_state)
            log("restore scheduler done")
        log("restore rng begin")
        torch.set_rng_state(self.cpu_rng_state)
        if torch.cuda.is_available() and self.cuda_rng_state is not None:
            torch.cuda.set_rng_state(self.cuda_rng_state)
        args.iteration = self.iteration
        args.curr_iteration = self.iteration
        args.consumed_train_samples = self.consumed_train_samples
        args.num_floating_point_operations_so_far = self.num_floating_point_operations_so_far
