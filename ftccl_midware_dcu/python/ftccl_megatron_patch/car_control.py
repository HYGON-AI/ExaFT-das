"""CAR's fault-generation control protocol, independent of training collectives."""
from dataclasses import asdict, replace
from pathlib import Path

from . import car, migration, state
from .car_profile import configuration_id


def commit_iteration(root, plan, iteration):
    directory = Path(root) / f"iteration.{iteration}"
    names = [directory / f"snapshot.{r}.json" for r in range(plan.world_size)]
    if not all(path.exists() for path in names):
        return None
    records = [migration.read_json(path) for path in names]
    if not all(record["state_complete"] for record in records):
        raise ValueError("CAR requires complete model, optimizer, scheduler and RNG state")
    targets = {record["target_samples"] for record in records}
    if len(targets) != 1 or not 0 <= records[0]["consumed_train_samples"] <= records[0]["target_samples"]:
        raise ValueError("CAR training progress/target differs across ranks")
    manifest = migration.commit_snapshot(directory, replace(plan, iteration=iteration))
    latest = Path(root) / "car.latest.json"
    if not latest.exists() or migration.read_json(latest)["iteration"] < iteration:
        migration.write_json(latest, {"generation": plan.generation, "iteration": iteration})
    return manifest


def _valid_state(root, plan, iteration, ranks):
    directory = Path(root) / f"iteration.{iteration}"
    try:
        manifest = migration.read_json(directory / "committed.json")
        topology = manifest["ranks"][0]["topology"]
        for rank in ranks:
            if not manifest["ranks"][rank]["state_complete"]:
                return False
            migration.validate_snapshot(directory, replace(plan, iteration=iteration), rank, topology)
    except (FileNotFoundError, ValueError, KeyError, IndexError, TypeError):
        return False
    return True


def _bypass_plan(plan, topology):
    if topology.get("use_megatron_fsdp") and topology["num_distributed_optimizer_instances"] <= 1:
        raise ValueError("fully sharded state has no complete surviving replica")
    keys = dict(world_size=plan.world_size,
                tp=topology["tensor_model_parallel_size"], pp=topology["pipeline_model_parallel_size"],
                cp=topology["context_parallel_size"], ep=topology["expert_model_parallel_size"],
                expert_tp=topology.get("expert_tensor_parallel_size") or topology["tensor_model_parallel_size"],
                num_instances=topology["num_distributed_optimizer_instances"],
                use_tp_pp_dp_mapping=bool(topology.get("use_tp_pp_dp_mapping", False)))
    _, _, dense, expert = state._topology_replicas(**keys)
    failed = state._closed_ranks(plan.victims, (dense, expert)) if keys["num_instances"] > 1 else plan.victims
    forward = state.build_forward_recovery_plan(
        generation=plan.generation, world_size=plan.world_size, failed_ranks=failed,
        tensor_model_parallel_size=keys["tp"], pipeline_model_parallel_size=keys["pp"],
        context_parallel_size=keys["cp"], expert_model_parallel_size=keys["ep"],
        expert_tensor_parallel_size=keys["expert_tp"],
        num_distributed_optimizer_instances=keys["num_instances"],
        use_tp_pp_dp_mapping=keys["use_tp_pp_dp_mapping"])
    # CAR preserves the target workload and GBS, increasing accumulation on the
    # survivors. Do not silently turn fewer ranks into fewer training samples.
    if topology["global_batch_size"] % (forward.new_data_parallel_size * topology["micro_batch_size"]):
        raise ValueError("survivor microbatch count is not integral at the original global batch size")
    return forward


def _spares_ready(root, plan):
    for rank in plan.victims:
        path = Path(root) / f"resource.{rank}.json"
        if not path.exists():
            return False
        resource = migration.read_json(path)
        original = migration.read_json(Path(root) / f"ready.{rank}.json")
        if not resource.get("joinable") or resource.get("fingerprint") != original["fingerprint"]:
            return False
    return True


def recovery_decision(root, plan, model):
    """Called once by the supervisor, after confirmed death and before execution."""
    latest = migration.read_json(Path(root) / "car.latest.json")
    if latest["generation"] != plan.generation or latest["iteration"] < plan.iteration:
        raise ValueError("CAR committed generation is stale")
    iteration = latest["iteration"]
    ranks = tuple(range(plan.world_size))
    records = migration.read_json(Path(root) / f"iteration.{iteration}/committed.json")["ranks"]
    topology = records[0]["topology"]
    completed, target = records[0]["consumed_train_samples"], records[0]["target_samples"]
    if completed >= target:
        raise ValueError("CAR received a failure after the workload was completed")
    spares = _spares_ready(root, plan)
    checkpoint_ok = _valid_state(root, plan, plan.iteration, ranks)
    migration_ok = _valid_state(root, plan, iteration, ranks)
    checkpoint_saved = None
    if checkpoint_ok:
        try:
            checkpoint_records = migration.read_json(Path(root) / f"iteration.{plan.iteration}/committed.json")["ranks"]
            saved = checkpoint_records[0]["consumed_train_samples"]
            checkpoint_ok = (checkpoint_records[0]["topology"] == topology
                             and isinstance(saved, (int, float)) and not isinstance(saved, bool)
                             and 0 <= saved <= completed
                             and all(record["consumed_train_samples"] == saved
                                     and record["target_samples"] == target for record in checkpoint_records))
            if checkpoint_ok:
                checkpoint_saved = saved
        except (FileNotFoundError, ValueError, KeyError, IndexError, TypeError):
            checkpoint_ok = False
    forward = None
    bypass_reason = None
    try:
        forward = _bypass_plan(plan, topology)
    except ValueError as exc:
        bypass_reason = str(exc)
    bypass_ok = forward is not None and _valid_state(root, plan, iteration, forward.active_ranks)
    bypass_topology = dict(topology)
    if forward is not None:
        bypass_topology.update(world_size=forward.new_world_size,
                               num_distributed_optimizer_instances=forward.new_num_distributed_optimizer_instances)
    configurations = dict(checkpoint=topology, migration=topology, bypass=bypass_topology)
    context = car.RecoveryContext(
        target, completed, "samples",
        checkpoint=car.CheckpointCandidate(checkpoint_ok, checkpoint_ok, spares,
                    checkpoint_saved, configuration_id(topology)),
        bypass=car.BypassCandidate(forward is not None, bypass_ok,
                    completed if bypass_ok else None, configuration_id(bypass_topology)),
        migration=car.MigrationCandidate(spares, spares, spares, migration_ok,
                    completed if migration_ok else None, configuration_id(topology)))

    def size(source_iteration, source_ranks):
        paths = [Path(root) / f"iteration.{source_iteration}/snapshot.{r}.pt" for r in source_ranks]
        return sum(path.stat().st_size for path in paths if path.exists())

    estimates = model.costs(configurations, dict(checkpoint=size(plan.iteration, ranks),
                                                 migration=size(iteration, plan.victims)))
    decision = car.select_recovery(context, **estimates)
    checkpoint = decision.strategy == "checkpoint"
    active = forward.active_ranks if decision.strategy == "bypass" else ranks
    result = dict(generation=plan.generation, failed_ranks=list(plan.victims),
                  strategy=decision.strategy, active_ranks=list(active),
                  source_iteration=plan.iteration if checkpoint else iteration,
                  completed_samples=completed, remaining_samples=target - completed,
                  rollback_samples=completed - checkpoint_saved if checkpoint else 0,
                  original_topology=topology, topology=configurations[decision.strategy],
                  context=asdict(context), costs_seconds=decision.costs_seconds,
                  rejected=decision.rejected, bypass_reason=bypass_reason)
    validate_decision(result, plan)
    return result


def validate_decision(decision, plan):
    strategy = decision["strategy"]
    if (decision["generation"] != plan.generation or tuple(decision["failed_ranks"]) != plan.victims
            or strategy not in {"checkpoint", "bypass", "migration"}
            or decision["source_iteration"] < plan.iteration):
        raise ValueError("CAR decision does not match the fault generation")
    expected = list(range(plan.world_size))
    topology = decision["original_topology"]
    expected_topology = dict(topology)
    if strategy == "bypass":
        forward = _bypass_plan(plan, topology)
        expected = list(forward.active_ranks)
        expected_topology.update(world_size=forward.new_world_size,
                                num_distributed_optimizer_instances=forward.new_num_distributed_optimizer_instances)
    if decision["active_ranks"] != expected or decision["topology"] != expected_topology:
        raise ValueError("CAR decision has an invalid resulting topology")
    if strategy == "checkpoint" and decision["source_iteration"] != plan.iteration:
        raise ValueError("CAR checkpoint decision uses the wrong rollback point")


def worker_action(decision, original_rank, incarnation):
    if original_rank not in decision["active_ranks"]:
        return "retire"
    if decision["strategy"] == "checkpoint" and incarnation == 0:
        return "restart"
    return "restore" if incarnation else "resume"
