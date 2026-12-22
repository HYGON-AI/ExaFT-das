# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Replica-closure topology operation shared by planning and ERC validation."""
from . import state


def survivor_plan(plan, topology):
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
