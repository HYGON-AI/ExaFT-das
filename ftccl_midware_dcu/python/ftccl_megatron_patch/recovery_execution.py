# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""ERC validation of plans supported by the snapshot/framework adapter."""
from dataclasses import replace

from .recovery_strategy import RecoveryPlan, default_registry


def execute_worker_operations(plan, *, launch, activate, rejoin=None):
    """Dispatch a full Bridge rendezvous with exactly one operation per rank."""
    operations = plan.launch_ranks + plan.activate_ranks + plan.rejoin_ranks
    if (len(set(operations)) != len(operations) or set(operations) != set(plan.active_ranks)
            or not set(plan.activate_ranks) <= set(plan.failed_ranks)
            or not set(plan.restart_ranks) <= set(plan.launch_ranks)
            or set(plan.rejoin_ranks) & set(plan.failed_ranks)
            or (plan.rejoin_ranks and rejoin is None)):
        raise ValueError("invalid or duplicate worker operations")
    for rank in plan.rejoin_ranks:
        rejoin(rank)
    for rank in plan.activate_ranks:
        activate(rank)
    for rank in plan.launch_ranks:
        launch(rank)


def validate_plan(recovery, fault, registry=None):
    if recovery.activate_ranks or recovery.rejoin_ranks:
        raise ValueError("snapshot adapter cannot activate or rejoin a resident worker")
    registry = default_registry() if registry is None else registry
    registry[recovery.strategy]
    if (recovery.generation != fault.generation or recovery.failed_ranks != fault.victims
            or recovery.source_iteration < fault.iteration):
        raise ValueError("CAR decision does not match the fault generation")
    world = set(range(fault.world_size))
    active, launches, restarts = map(set, (recovery.active_ranks, recovery.launch_ranks, recovery.restart_ranks))
    if (not active or 0 not in active or not active <= world
            or recovery.active_ranks != tuple(sorted(active))
            or len(launches) != len(recovery.launch_ranks) or len(restarts) != len(recovery.restart_ranks)
            or not restarts <= launches <= active
            or launches != restarts | (set(fault.victims) & active)):
        raise ValueError("invalid recovery participants or worker operations")
    original = recovery.original_topology
    if original.get("world_size") != fault.world_size:
        raise ValueError("invalid original topology")
    expected = dict(original)
    if active != world:
        from .recovery_topology import survivor_plan
        transition = survivor_plan(replace(fault, victims=tuple(sorted(world - active))), original)
        if tuple(transition.active_ranks) != recovery.active_ranks:
            raise ValueError("recovery plan removes an incomplete replica")
        expected.update(world_size=transition.new_world_size,
                        num_distributed_optimizer_instances=transition.new_num_distributed_optimizer_instances)
    if recovery.topology != expected:
        raise ValueError("CAR decision has an invalid resulting topology")
    overrides = {}
    if active != world:
        overrides["--num-distributed-optimizer-instances"] = str(expected["num_distributed_optimizer_instances"])
    if recovery.argv_overrides != overrides:
        raise ValueError("recovery arguments do not match resulting topology")
    return recovery


def decode_plan(decision, fault, registry=None):
    try:
        recovery = RecoveryPlan.from_dict(decision)
    except (KeyError, TypeError) as exc:
        raise ValueError("incomplete RecoveryPlan") from exc
    return validate_plan(recovery, fault, registry)
