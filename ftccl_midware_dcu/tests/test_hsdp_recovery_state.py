# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
import os
import random
import sys
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, os.environ.get("MEGATRON_HOME", str(ROOT.parent.parent / "Megatron-LM")))

from ftccl_megatron_patch import runtime, state


class ForwardRecoveryPlanTest(unittest.TestCase):
    def test_hsdp_shrink_preserves_inner_size(self):
        plan = state.build_forward_recovery_plan(
            generation=1,
            world_size=8,
            failed_ranks=(4, 5),
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
            expert_model_parallel_size=1,
            num_distributed_optimizer_instances=4,
        )

        self.assertEqual(plan.active_ranks, (0, 1, 2, 3, 6, 7))
        self.assertEqual(plan.new_world_size, 6)
        self.assertEqual(plan.old_data_parallel_size, 8)
        self.assertEqual(plan.new_data_parallel_size, 6)
        self.assertEqual(plan.intra_partial_data_parallel_size, 2)
        self.assertEqual(plan.new_num_distributed_optimizer_instances, 3)

    def test_fccl_plan_uses_actual_parent_rank_order(self):
        plan = state.build_forward_recovery_plan(
            generation=1,
            world_size=8,
            failed_ranks=(2, 3),
            num_distributed_optimizer_instances=4,
        )

        fccl_plan = state.build_fccl_replica_all_reduce_plan(
            plan,
            parent_ranks=(6, 2, 4, 0),
        )

        self.assertEqual(fccl_plan.parent_ranks, (6, 2, 4, 0))
        self.assertEqual(fccl_plan.survivor_ranks, (0, 2, 3))

    def test_fccl_plan_skips_group_without_failed_rank(self):
        plan = state.build_forward_recovery_plan(
            generation=1,
            world_size=8,
            failed_ranks=(2, 3),
            num_distributed_optimizer_instances=4,
        )

        fccl_plan = state.build_fccl_replica_all_reduce_plan(
            plan,
            parent_ranks=(0, 4, 6),
        )

        self.assertIsNone(fccl_plan)

    def test_fccl_plan_rejects_removing_entire_group(self):
        plan = state.build_forward_recovery_plan(
            generation=1,
            world_size=8,
            failed_ranks=(2, 3),
            num_distributed_optimizer_instances=4,
        )

        with self.assertRaisesRegex(ValueError, "every rank in an HSDP outer group"):
            state.build_fccl_replica_all_reduce_plan(
                plan,
                parent_ranks=(2, 3),
            )

    def test_ep_strict_rejects_split_expert_replica(self):
        with self.assertRaisesRegex(ValueError, "minimal_closure"):
            state.resolve_hsdp_replica_failure_choice(
                world_size=16,
                logical_replica=2,
                tensor_model_parallel_size=1,
                pipeline_model_parallel_size=2,
                context_parallel_size=4,
                expert_model_parallel_size=2,
                num_distributed_optimizer_instances=4,
                use_tp_pp_dp_mapping=True,
                replica_closure_mode="strict",
            )

    def test_ep_expand_uses_minimal_closure(self):
        choice = state.resolve_hsdp_replica_failure_choice(
            world_size=16,
            logical_replica=2,
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=2,
            context_parallel_size=4,
            expert_model_parallel_size=2,
            num_distributed_optimizer_instances=4,
            use_tp_pp_dp_mapping=True,
            replica_closure_mode="expand",
        )
        self.assertEqual(choice.requested_ranks, (8, 9, 12, 13))
        self.assertEqual(choice.failed_ranks, tuple(range(8, 16)))
    def test_repeated_logical_replica_is_reinterpreted_after_each_shrink(self):
        args = SimpleNamespace(
            world_size=8,
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
            expert_model_parallel_size=1,
            expert_tensor_parallel_size=1,
            num_distributed_optimizer_instances=4,
            use_tp_pp_dp_mapping=False,
        )
        plans = state.build_hsdp_failure_sequence(args, (1, 1, 1))

        self.assertEqual([plan.failed_ranks for plan in plans], [(2, 3), (2, 3), (2, 3)])
        self.assertEqual(
            [plan.original_failed_ranks for plan in plans],
            [(2, 3), (4, 5), (6, 7)],
        )

    def test_random_sequence_only_selects_removable_replicas(self):
        rng = random.Random(7)
        args = SimpleNamespace(
            world_size=8,
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
            expert_model_parallel_size=1,
            expert_tensor_parallel_size=1,
            num_distributed_optimizer_instances=4,
            use_tp_pp_dp_mapping=False,
        )
        plans = state.build_hsdp_failure_sequence(args, ("random",) * 3, rng=rng)

        self.assertEqual(len(plans), 3)
        self.assertTrue(all(0 not in plan.original_failed_ranks for plan in plans))
        self.assertEqual([plan.recovery_plan.new_world_size for plan in plans], [6, 4, 2])


class InMemoryTrainingStateTest(unittest.TestCase):
    def test_fsdp_snapshot_uses_main_weights_before_state_dict(self):
        model = torch.nn.Linear(2, 1, bias=False)
        main = torch.tensor([[1.0003, 1.0007]])
        model.weight.data.copy_(main.to(torch.bfloat16))
        replace = mock.Mock(side_effect=lambda: model.weight.data.copy_(main))
        wrapper = SimpleNamespace(
            ddp_config=SimpleNamespace(use_megatron_fsdp=True),
            module=SimpleNamespace(_replace_param_with_distributed_if_needed=replace),
        )
        with mock.patch.object(state, "_unwrap_model_chunks", return_value=[model]):
            snapshot = state.InMemoryTrainingState.capture(
                iteration=3, consumed_train_samples=12, num_floating_point_operations_so_far=0,
                model=[wrapper], optimizer=None, opt_param_scheduler=None,
            )
            self.assertTrue(torch.equal(snapshot.model_state_dicts[0]["weight"], main))
            model.weight.data.zero_()
            snapshot.restore(args=SimpleNamespace(), model=[wrapper], optimizer=None, opt_param_scheduler=None)
        self.assertEqual(replace.call_count, 2)
        self.assertTrue(torch.equal(model.weight, main))

    def test_retargets_dtensor_state_to_the_rebuilt_mesh(self):
        from torch.distributed.tensor import DTensor

        saved_local = torch.ones(2)
        target_local = torch.zeros(2)
        saved = SimpleNamespace(to_local=lambda: saved_local)
        target = SimpleNamespace(
            to_local=lambda: target_local,
            device_mesh=object(),
            placements=(object(),),
            shape=torch.Size((2,)),
            stride=lambda: (1,),
        )
        rebuilt = object()

        with mock.patch.object(DTensor, "from_local", return_value=rebuilt) as from_local:
            retargeted = state._retarget_dtensor_state_dict(
                {"weight": saved},
                {"weight": target},
            )

        self.assertIs(retargeted["weight"], rebuilt)
        from_local.assert_called_once_with(
            saved_local,
            device_mesh=target.device_mesh,
            placements=target.placements,
            run_check=False,
            shape=target.shape,
            stride=(1,),
        )

    def test_restores_model_optimizer_and_iteration(self):
        torch.manual_seed(7)
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
        loss = model(torch.ones(1, 2)).sum()
        loss.backward()
        optimizer.step()
        args = SimpleNamespace()
        snapshot = state.InMemoryTrainingState.capture(
            iteration=4,
            consumed_train_samples=32,
            num_floating_point_operations_so_far=12.5,
            model=[model],
            optimizer=optimizer,
            opt_param_scheduler=None,
        )
        expected = {name: value.detach().clone() for name, value in model.state_dict().items()}
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        snapshot.restore(args=args, model=[model], optimizer=optimizer, opt_param_scheduler=None)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, expected[name]))
        self.assertEqual(args.iteration, 4)
        self.assertEqual(args.consumed_train_samples, 32)

    def test_restores_megatron_fsdp_inner_optimizer_state(self):
        model = torch.nn.Linear(2, 1)
        inner = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
        wrapper = SimpleNamespace(
            ddp_config=SimpleNamespace(use_megatron_fsdp=True),
            optimizer=inner,
            load_state_dict=inner.load_state_dict,
        )
        model(torch.ones(1, 2)).sum().backward()
        inner.step()
        snapshot = state.InMemoryTrainingState.capture(
            iteration=2,
            consumed_train_samples=8,
            num_floating_point_operations_so_far=3.0,
            model=[model],
            optimizer=wrapper,
            opt_param_scheduler=None,
        )
        expected = snapshot.optimizer_state_dict
        inner.state.clear()

        snapshot.restore(
            args=SimpleNamespace(),
            model=[model],
            optimizer=wrapper,
            opt_param_scheduler=None,
        )

        self.assertEqual(inner.state_dict()["state"].keys(), expected["state"].keys())

    def test_retargets_megatron_fsdp_optimizer_dtensor_to_rebuilt_mesh(self):
        from torch.distributed.tensor import DTensor

        saved_local = torch.ones(2)
        target_local = torch.zeros(2)
        saved = SimpleNamespace(to_local=lambda: saved_local)
        target = SimpleNamespace(
            to_local=lambda: target_local,
            device_mesh=object(),
            placements=(object(),),
            shape=torch.Size((2,)),
            stride=lambda: (1,),
        )
        rebuilt = object()
        inner = SimpleNamespace(
            param_groups=[{"params": [target]}],
            load_state_dict=mock.Mock(),
        )
        wrapper = SimpleNamespace(
            ddp_config=SimpleNamespace(use_megatron_fsdp=True),
            optimizer=inner,
            load_state_dict=inner.load_state_dict,
        )
        for step in (3, torch.tensor(3.0)):
            optimizer_state = {
                "state": {7: {"exp_avg": saved, "step": step}},
                "param_groups": [{"params": [7]}],
            }
            with mock.patch.object(DTensor, "from_local", return_value=rebuilt):
                state._restore_optimizer_state(wrapper, optimizer_state)
            restored = inner.load_state_dict.call_args.args[0]
            self.assertIs(restored["state"][7]["exp_avg"], rebuilt)
            self.assertIs(restored["state"][7]["step"], step)

    def test_captures_megatron_fsdp_state_from_each_chained_optimizer(self):
        first_state = {"state": {0: {"exp_avg": torch.ones(1)}}, "param_groups": []}
        second_state = {"state": {0: {"exp_avg": torch.ones(2)}}, "param_groups": []}
        first = SimpleNamespace(
            ddp_config=SimpleNamespace(use_megatron_fsdp=True),
            optimizer=SimpleNamespace(state_dict=lambda: first_state),
        )
        second = SimpleNamespace(
            ddp_config=SimpleNamespace(use_megatron_fsdp=True),
            optimizer=SimpleNamespace(state_dict=lambda: second_state),
        )
        chained = SimpleNamespace(
            chained_optimizers=[first, second],
            state_dict=lambda: [{"metadata": 1}, {"metadata": 2}],
        )

        captured = state._capture_optimizer_state(chained)

        self.assertEqual(len(captured), 2)
        self.assertTrue(torch.equal(captured[0]["state"][0]["exp_avg"], torch.ones(1)))
        self.assertTrue(torch.equal(captured[1]["state"][0]["exp_avg"], torch.ones(2)))

    def test_retargets_each_chained_optimizer_state(self):
        from torch.distributed.tensor import DTensor

        saved = [SimpleNamespace(to_local=lambda: torch.ones(1)) for _ in range(2)]
        targets = [
            SimpleNamespace(
                to_local=lambda: torch.zeros(1),
                device_mesh=object(),
                placements=(object(),),
                shape=torch.Size((1,)),
                stride=lambda: (1,),
            )
            for _ in range(2)
        ]
        leaves = [
            SimpleNamespace(
                ddp_config=SimpleNamespace(use_megatron_fsdp=True),
                optimizer=SimpleNamespace(param_groups=[{"params": [target]}]),
            )
            for target in targets
        ]
        chained = SimpleNamespace(
            chained_optimizers=leaves,
            load_state_dict=mock.Mock(),
        )
        optimizer_state = [
            {
                "state": {index: {"exp_avg": saved[index]}},
                "param_groups": [{"params": [index]}],
            }
            for index in range(2)
        ]
        rebuilt = [object(), object()]

        with mock.patch.object(DTensor, "from_local", side_effect=rebuilt):
            state._restore_optimizer_state(chained, optimizer_state)

        restored = chained.load_state_dict.call_args.args[0]
        self.assertIs(restored[0]["state"][0]["exp_avg"], rebuilt[0])
        self.assertIs(restored[1]["state"][1]["exp_avg"], rebuilt[1])

    def test_rejects_optimizer_dtensor_local_shape_change(self):
        saved = SimpleNamespace(to_local=lambda: torch.ones(2))
        target = SimpleNamespace(to_local=lambda: torch.zeros(3))
        inner = SimpleNamespace(
            param_groups=[{"params": [target]}],
            load_state_dict=mock.Mock(),
        )
        wrapper = SimpleNamespace(
            ddp_config=SimpleNamespace(use_megatron_fsdp=True),
            optimizer=inner,
            load_state_dict=inner.load_state_dict,
        )
        optimizer_state = {
            "state": {0: {"exp_avg": saved}},
            "param_groups": [{"params": [0]}],
        }

        with self.assertRaisesRegex(RuntimeError, "local shape"):
            state._restore_optimizer_state(wrapper, optimizer_state)

    def test_rejects_optimizer_param_group_mismatch(self):
        inner = SimpleNamespace(
            param_groups=[{"params": [object(), object()]}],
            load_state_dict=mock.Mock(),
        )
        wrapper = SimpleNamespace(
            ddp_config=SimpleNamespace(use_megatron_fsdp=True),
            optimizer=inner,
            load_state_dict=inner.load_state_dict,
        )
        optimizer_state = {
            "state": {0: {"exp_avg": torch.ones(1)}},
            "param_groups": [{"params": [0]}],
        }

        with self.assertRaisesRegex(RuntimeError, "optimizer parameter count changed"):
            state._restore_optimizer_state(wrapper, optimizer_state)


class RuntimeTopologyTest(unittest.TestCase):
    def test_applies_hsdp_shrink_plan_without_flattening_to_dp(self):
        args = SimpleNamespace(
            rank=6,
            world_size=8,
            data_parallel_size=8,
            global_batch_size=8,
            micro_batch_size=1,
            num_distributed_optimizer_instances=4,
        )
        plan = state.build_forward_recovery_plan(
            generation=1,
            world_size=8,
            failed_ranks=(4, 5),
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
            expert_model_parallel_size=1,
            num_distributed_optimizer_instances=4,
        )
        old_rank = os.environ.get("RANK")
        old_world_size = os.environ.get("WORLD_SIZE")
        try:
            runtime.apply_recovery_plan_to_args(args, plan, new_rank=4)
        finally:
            if old_rank is None:
                os.environ.pop("RANK", None)
            else:
                os.environ["RANK"] = old_rank
            if old_world_size is None:
                os.environ.pop("WORLD_SIZE", None)
            else:
                os.environ["WORLD_SIZE"] = old_world_size

        self.assertEqual(args.rank, 4)
        self.assertEqual(args.world_size, 6)
        self.assertEqual(args.data_parallel_size, 6)
        self.assertEqual(args.global_batch_size, 6)
        self.assertEqual(args.num_distributed_optimizer_instances, 3)


class LogicalRequestTest(unittest.TestCase):
    def test_canonical_plan_waits_for_supervisor_kill_and_maps_original_ranks(self):
        args = SimpleNamespace(
            world_size=6,
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
            expert_model_parallel_size=1,
            expert_tensor_parallel_size=1,
            num_distributed_optimizer_instances=3,
            use_tp_pp_dp_mapping=False,
        )
        current_to_original = (0, 1, 4, 5, 6, 7)
        with tempfile.TemporaryDirectory() as directory:
            request_path = Path(directory) / "bypass_request.json"
            request_path.write_text(
                json.dumps(
                    {
                        "generation": 2,
                        "world_size": 8,
                        "requested_replica": 1,
                    }
                )
            )
            with mock.patch.dict(
                os.environ,
                {"FTCCL_BYPASS_DIR": directory, "RANK": "0"},
                clear=False,
            ):
                failed = state.ensure_hsdp_request_plan(
                    args,
                    current_to_original=current_to_original,
                )

            canonical = json.loads(request_path.read_text())
            self.assertEqual(failed, (2, 3))
            self.assertEqual(canonical["failed_ranks"], [2, 3])
            self.assertEqual(canonical["physical_failed_ranks"], [4, 5])
            self.assertFalse((Path(directory) / "trigger").exists())


if __name__ == "__main__":
    unittest.main()
