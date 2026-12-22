# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
import os
import sys
import unittest
import inspect
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, os.environ.get("MEGATRON_HOME", str(ROOT.parent.parent / "Megatron-LM")))

from ftccl_megatron_patch import installer, runtime, state
from megatron.core.rerun_state_machine import RerunMode, RerunState, RerunStateMachine


class MemoryStore:
    def __init__(self):
        self.values = {}

    def set(self, key, value):
        self.values[key] = str(value).encode()

    def get(self, key):
        return self.values[key]

    def add(self, key, amount):
        value = int(self.values.get(key, b"0")) + amount
        self.values[key] = str(value).encode()
        return value

    def check(self, keys):
        return all(key in self.values for key in keys)


class RecoveryModeTest(unittest.TestCase):
    def test_dp_is_the_compatible_default(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(state.recovery_mode(), "dp")

    def test_hsdp_install_defaults_plan_poll_without_overriding_user_value(self):
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(runtime, "install_hsdp_recovery_runtime"),
        ):
            installer._install_hsdp_training_patch()
            self.assertEqual(os.environ["FCCL_REPLICA_PLAN_POLL_MS"], "5000")
            self.assertEqual(os.environ["FTCCL_HSDP_RECOVERY_WATCHER"], "1")
            self.assertEqual(os.environ["NCCL_REPLICA_PLAN_AUTO_ACTIVATE"], "0")

        with (
            mock.patch.dict(
                os.environ,
                {"FCCL_REPLICA_PLAN_POLL_MS": "9000"},
                clear=True,
            ),
            mock.patch.object(runtime, "install_hsdp_recovery_runtime"),
        ):
            installer._install_hsdp_training_patch()
            self.assertEqual(os.environ["FCCL_REPLICA_PLAN_POLL_MS"], "9000")

    def test_hsdp_mode_is_explicit(self):
        with mock.patch.dict(os.environ, {"FTCCL_RECOVERY_MODE": "hsdp"}, clear=True):
            self.assertEqual(state.recovery_mode(), "hsdp")

    def test_invalid_mode_is_rejected(self):
        with mock.patch.dict(os.environ, {"FTCCL_RECOVERY_MODE": "other"}, clear=True):
            with self.assertRaisesRegex(ValueError, "FTCCL_RECOVERY_MODE"):
                state.recovery_mode()


class FcclActivationSourceTest(unittest.TestCase):
    def test_survivor_prepare_preserves_existing_connect_masks(self):
        source = (ROOT.parent / "custom-rccl-dtk-26.04" / "src" / "init.cc").read_text()
        start = source.index("ncclResult_t ncclCommPrepareSurvivorTopo")
        end = source.index("static ncclResult_t ncclCommSetSurvivorTopoUserRanks", start)

        self.assertNotIn("ncclCommClearSurvivorConnectMasks", source[start:end])

    def test_replica_plan_activation_covers_every_enqueued_collective(self):
        source = (ROOT.parent / "custom-rccl-dtk-26.04" / "src" / "enqueue.cc").read_text()
        start = source.index("ncclResult_t ncclEnqueueCheck(struct ncclInfo* info)")
        end = source.index("NCCL_API(ncclResult_t, ncclRedOpCreatePreMulSum", start)

        self.assertIn("fcclTryActivateReplicaAllReducePlan(info->comm)", source[start:end])

    def test_inflight_recovery_uses_a_transient_device_flag(self):
        device = (ROOT.parent / "custom-rccl-dtk-26.04" / "src" / "include" / "device.h").read_text()
        primitives = (
            ROOT.parent / "custom-rccl-dtk-26.04" / "src" / "device" / "primitives.h"
        ).read_text()

        self.assertIn("replicaRecoveryFlag", device)
        self.assertIn("ncclShmem.comm.replicaRecoveryFlag", primitives)

    def test_hsdp_watcher_only_signals_the_library(self):
        source = (ROOT / "src" / "ftccl_midware.cpp").read_text()
        start = source.index("void hsdpRecoveryWatcher")
        start_watcher = source.index("void startHsdpRecoveryWatcher", start)
        end_watcher = source.index("\n}\n", start_watcher) + 3
        starter = source[start_watcher:end_watcher]
        watcher = source[start:start_watcher]

        self.assertIn("fcclSignalReplicaAllReduceRecovery", watcher)
        self.assertIn("fcclSignalReplicaAllReduceRecoveryForComm", watcher)
        self.assertIn("gHsdpInterruptGeneration.store", watcher)
        self.assertNotIn("ncclCommPrepareSurvivorTopo", watcher)
        self.assertNotIn("ncclCommActivateSurvivorTopo", watcher)
        self.assertIn('envFlag("FTCCL_HSDP_RECOVERY_WATCHER", false)', starter)

    def test_hsdp_host_interrupt_is_generation_scoped(self):
        source = (ROOT / "src" / "ftccl_midware.cpp").read_text()
        start = source.index("ncclResult_t performBypassIfNeeded")
        end = source.index("int mapRoot", start)
        dispatch = source[start:end]

        self.assertIn("gHsdpInterruptGeneration", dispatch)
        self.assertIn("gHsdpAcknowledgedGeneration", dispatch)
        self.assertIn("return ncclSystemError", dispatch)
        self.assertIn('extern "C" int ftcclHsdpAcknowledgeRecovery', source)

    def test_pipeline_p2p_ops_share_hsdp_interrupt_and_group_replay(self):
        source = (ROOT / "src" / "ftccl_midware.cpp").read_text()

        self.assertIn("OpKind::Send", source)
        self.assertIn("OpKind::Recv", source)
        self.assertIn('loadSym(realSend, "ncclSend")', source)
        self.assertIn('loadSym(realRecv, "ncclRecv")', source)

        send_start = source.index('extern "C" ncclResult_t ncclSend')
        recv_start = source.index('extern "C" ncclResult_t ncclRecv')
        send = source[send_start:recv_start]
        recv = source[recv_start:]
        for wrapper, operation in ((send, "send"), (recv, "recv")):
            self.assertIn("deferOp(pending)", wrapper)
            self.assertIn(
                f'performBypassIfNeeded(comm, "{operation}")', wrapper
            )

        self.assertIn("trackHsdpInterruptComm(comm)", source)
        self.assertIn("interruptibleHsdpComms()", source)
        self.assertIn("gHsdpInterruptComms.clear()", source)

    def test_hsdp_outer_communicator_is_bound_by_the_next_all_reduce(self):
        source = (ROOT / "src" / "ftccl_midware.cpp").read_text()
        all_reduce = source.index('extern "C" ncclResult_t ncclAllReduce')
        defer = source.index("deferOp(pending)", all_reduce)
        bind = source.index("bindNextHsdpCollective(comm)", all_reduce)

        self.assertIn('extern "C" int ftcclHsdpBindNextCollective()', source)
        self.assertIn("thread_local bool tlsBindNextHsdpCollective", source)
        self.assertLess(bind, defer)

    def test_hsdp_bound_communicators_are_reset_and_deduplicated(self):
        source = (ROOT / "src" / "ftccl_midware.cpp").read_text()

        self.assertIn("std::vector<ncclComm_t> gHsdpBoundComms", source)
        self.assertIn("std::find(gHsdpBoundComms.begin()", source)
        self.assertIn('extern "C" int ftcclHsdpResetBoundCollectives()', source)
        self.assertIn("gHsdpBoundComms.clear()", source)

    def test_hsdp_watcher_signals_every_bound_communicator_before_interrupt(self):
        source = (ROOT / "src" / "ftccl_midware.cpp").read_text()
        start = source.index("void hsdpRecoveryWatcher")
        end = source.index("void startHsdpRecoveryWatcher", start)
        watcher = source[start:end]

        self.assertIn("for (ncclComm_t comm : boundComms)", watcher)
        self.assertIn("allBoundSignaled", watcher)
        self.assertLess(
            watcher.index("for (ncclComm_t comm : boundComms)"),
            watcher.index("gHsdpInterruptGeneration.store"),
        )

    def test_hsdp_signal_only_mode_disables_enqueue_activation(self):
        source = (ROOT.parent / "custom-rccl-dtk-26.04" / "src" / "init.cc").read_text()
        start = source.index("ncclResult_t fcclTryActivateReplicaAllReducePlan")
        end = source.index("NCCL_API(ncclResult_t, fcclBypassFailedRanks", start)
        activation = source[start:end]

        self.assertIn(
            'NCCL_PARAM(ReplicaPlanAutoActivate, "REPLICA_PLAN_AUTO_ACTIVATE", 1);',
            source,
        )
        self.assertIn(
            "if (!ncclParamReplicaPlanAutoActivate()) return ncclSuccess;",
            activation,
        )

    def test_recovery_match_diagnostics_are_opt_in(self):
        source = (ROOT.parent / "custom-rccl-dtk-26.04" / "src" / "init.cc").read_text()
        start = source.index("ncclResult_t fcclSignalReplicaAllReduceRecovery")
        end = source.index("ncclResult_t fcclTryActivateReplicaAllReducePlan", start)
        signal = source[start:end]

        self.assertIn(
            'NCCL_PARAM(ReplicaRecoveryDiagnostics, "REPLICA_RECOVERY_DIAGNOSTICS", 0);',
            source,
        )
        self.assertIn("ncclParamReplicaRecoveryDiagnostics()", signal)
        self.assertIn("scope=%s matched", signal)
        self.assertIn("firstMismatch=%d expected=%d actual=%d", signal)
        self.assertIn(
            "readyPlans=%zu globalMatches=%d localOuterMatches=%d",
            signal,
        )

    def test_exact_comm_signal_only_sets_the_recovery_flag(self):
        source = (ROOT.parent / "custom-rccl-dtk-26.04" / "src" / "init.cc").read_text()
        start = source.index("fcclSignalReplicaAllReduceRecoveryForComm")
        end = source.index("ncclResult_t fcclTryActivateReplicaAllReducePlan", start)
        exact_signal = source[start:end]

        self.assertIn("entry.comm != comm", exact_signal)
        self.assertIn("entry.comm->replicaRecoveryFlag", exact_signal)
        self.assertIn("scope=local_outer exact_bound matched", exact_signal)
        self.assertNotIn("ncclCommPrepareSurvivorTopo", exact_signal)
        self.assertNotIn("ncclCommActivateSurvivorTopo", exact_signal)


class InstallerDispatchTest(unittest.TestCase):
    def setUp(self):
        installer.RUNTIME.installed = False

    def tearDown(self):
        installer.RUNTIME.installed = False

    def test_dp_mode_keeps_original_install_sequence(self):
        with (
            mock.patch.dict(os.environ, {"FTCCL_PATCH_ENABLE": "1"}, clear=True),
            mock.patch.object(installer, "_install_parallel_state_patch") as parallel,
            mock.patch.object(installer, "_install_dataloader_patch") as dataloader,
            mock.patch.object(installer, "_install_training_patch") as training,
            mock.patch.object(installer, "_install_hsdp_training_patch") as hsdp,
        ):
            installer.install()

        parallel.assert_called_once_with()
        dataloader.assert_called_once_with()
        training.assert_called_once_with()
        hsdp.assert_not_called()

    def test_hsdp_mode_does_not_install_dp_view_patch(self):
        with (
            mock.patch.dict(
                os.environ,
                {"FTCCL_PATCH_ENABLE": "1", "FTCCL_RECOVERY_MODE": "hsdp"},
                clear=True,
            ),
            mock.patch.object(installer, "_install_parallel_state_patch") as parallel,
            mock.patch.object(installer, "_install_dataloader_patch") as dataloader,
            mock.patch.object(installer, "_install_training_patch") as training,
            mock.patch.object(installer, "_install_hsdp_training_patch") as hsdp,
        ):
            installer.install()

        parallel.assert_not_called()
        dataloader.assert_not_called()
        training.assert_not_called()
        hsdp.assert_called_once_with()


class ControlPlaneTest(unittest.TestCase):
    def test_plan_round_trip_uses_out_of_band_store(self):
        store = MemoryStore()
        control = state.HsdpControlPlane(rank=0, world_size=8, store=store)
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

        self.assertIsNone(control.pending_plan_generation(0))

        control.publish_plan(plan)

        self.assertEqual(control.pending_plan_generation(0), 1)
        self.assertIsNone(control.pending_plan_generation(1))
        self.assertEqual(control.wait_plan(1), plan)

    def test_single_survivor_barrier_releases_without_polling(self):
        store = MemoryStore()
        control = state.HsdpControlPlane(rank=3, world_size=8, store=store)

        control.barrier("generation/1/rebuilt", (3,))

        self.assertEqual(store.get("generation/1/rebuilt/released"), b"1")


class FcclBypassDispatchTest(unittest.TestCase):
    def test_training_completion_rejects_early_return(self):
        with self.assertRaisesRegex(RuntimeError, "iteration 3 before target 10"):
            runtime._validate_training_completion((3, 1.0), target_iteration=10)

        self.assertEqual(
            runtime._validate_training_completion((10, 1.0), target_iteration=10),
            10,
        )

    def test_training_completion_synchronizes_before_control_store_release(self):
        source = inspect.getsource(runtime._train_with_hsdp_recovery)
        completed = source.index("completed_iteration = _validate_training_completion(")
        barrier = source.index("dist.barrier()", completed)
        marker = source.index('f"training_complete.', completed)
        returned = source.index("return result", completed)
        self.assertLess(completed, barrier)
        self.assertLess(barrier, marker)
        self.assertLess(marker, returned)

    def test_recovery_hooks_and_train_loop_use_rebuilt_model_config(self):
        source = inspect.getsource(runtime._train_with_hsdp_recovery)
        refresh = source[source.index("def refresh_training_hooks("):]
        config = refresh.index("config = training.get_model_config(rebuilt_model[0])")
        self.assertIn("nonlocal config", refresh[:config])
        self.assertLess(config, refresh.index("config.grad_scale_func ="))
        self.assertLess(config, refresh.index("config.finalize_model_grads_func ="))

    def test_successful_training_keeps_process_groups_for_pretrain_epilogue(self):
        source = inspect.getsource(runtime._train_with_hsdp_recovery)
        completion = source[source.index("manager.signal_finished()") :]

        returned = completion.index("return result")

        self.assertNotIn(
            "_shutdown_hsdp_distributed_runtime()",
            completion[:returned],
        )

    def test_hsdp_runtime_registers_process_group_shutdown_at_exit(self):
        source = inspect.getsource(runtime.install_hsdp_recovery_runtime)

        self.assertIn(
            "atexit.register(_shutdown_hsdp_distributed_runtime)",
            source,
        )

    def test_hsdp_shutdown_clears_bindings_before_destroying_process_groups(self):
        order = []

        with (
            mock.patch.dict(os.environ, {"FTCCL_HSDP_ATEXIT_CLEANUP": "1", "FTCCL_HSDP_DESTROY_PG_AT_EXIT": "1"}),
            mock.patch.object(
                runtime,
                "_reset_bound_hsdp_collectives",
                side_effect=lambda: order.append("reset"),
            ),
            mock.patch.object(
                runtime, "_destroy_model_parallel_for_recovery",
                side_effect=lambda _: order.append("model_parallel"),
            ),
            mock.patch(
                "torch.distributed.is_initialized",
                return_value=True,
            ),
            mock.patch(
                "torch.distributed.destroy_process_group",
                side_effect=lambda: order.append("default_pg"),
            ),
        ):
            runtime._shutdown_hsdp_distributed_runtime()

        self.assertEqual(order, ["reset", "model_parallel", "default_pg"])

    def test_outer_train_loop_recovers_errors_outside_train_step(self):
        source = inspect.getsource(runtime._train_with_hsdp_recovery)
        outer_loop = source[source.index("while True:") :]

        handler = outer_loop.index("except BaseException as exc:")
        recoverable = outer_loop.index("state.is_recoverable_comm_error(exc)", handler)
        triggered = outer_loop.index("manager.has_triggered_request()", recoverable)
        recover = outer_loop.index("maybe_recover(last_state, force=force_recover)", triggered)
        restart = outer_loop.index("except _RestartHsdpTraining:", recover)
        self.assertLess(handler, recoverable)
        self.assertLess(recoverable, triggered)
        self.assertLess(triggered, recover)
        self.assertLess(recover, restart)

    def test_pending_request_waits_for_a_complete_iteration(self):
        manager = object.__new__(runtime.HsdpRecoveryManager)
        manager.recovery_enabled = False
        manager.pending_plan = None
        manager._request = mock.Mock()

        self.assertIsNone(manager.prepare_pending_request())
        manager._request.assert_not_called()

    def test_nonzero_rank_uses_rank0_published_request_poll_result(self):
        manager = object.__new__(runtime.HsdpRecoveryManager)
        manager.recovery_enabled = True
        manager.pending_plan = None
        manager.generation = 0
        manager.request_poll_index = 0
        manager.ready_request_decision_done = False
        manager.args = SimpleNamespace(rank=1, world_size=16)
        manager.current_to_original = tuple(range(16))
        manager.control_plane = mock.Mock()
        manager.control_plane.store.get.return_value = b"0"
        manager._request = mock.Mock()

        self.assertIsNone(manager.prepare_pending_request())

        manager._request.assert_not_called()
        manager.control_plane.store.set.assert_not_called()
        manager.control_plane.store.get.assert_called_once_with("hsdp_recovery/0/request_decision/0")
        manager.control_plane.pending_plan_generation.assert_not_called()
        self.assertEqual(manager.request_poll_index, 1)

    def test_three_complete_iterations_enable_recovery_after_all_ranks_are_ready(self):
        manager = object.__new__(runtime.HsdpRecoveryManager)
        manager.args = SimpleNamespace(
            world_size=8,
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
            expert_model_parallel_size=1,
            expert_tensor_parallel_size=1,
            num_distributed_optimizer_instances=4,
        )
        manager.control_plane = mock.Mock()
        manager.current_to_original = tuple(range(8))
        manager.generation = 0
        manager.original_rank = 0
        manager.recovery_enabled = False
        manager.iteration_durations = []
        manager.last_iteration_completed_at = 10.0
        manager.prepare_pending_request = mock.Mock()

        with mock.patch.object(state, "touch_marker") as touch_marker:
            manager.mark_iteration_complete(now=11.0)
            manager.mark_iteration_complete(now=13.0)
            self.assertFalse(manager.recovery_enabled)
            manager.mark_iteration_complete(now=16.0)

        manager.control_plane.barrier.assert_called_once_with(
            "hsdp_recovery/0/state_ready",
            tuple(range(8)),
        )
        marker_name, marker_text = touch_marker.call_args.args
        self.assertEqual(marker_name, "middleware_ready")
        self.assertIn('"iteration_durations": [1.0, 2.0, 3.0]', marker_text)
        self.assertTrue(manager.recovery_enabled)
        manager.prepare_pending_request.assert_called_once_with()

    def test_runtime_fccl_plans_register_only_global_plan(self):
        plan = state.build_forward_recovery_plan(
            generation=1,
            world_size=8,
            failed_ranks=(2, 3),
            num_distributed_optimizer_instances=4,
        )
        outer_group = object()

        with (
            mock.patch(
                "megatron.core.parallel_state.get_inter_distributed_optimizer_instance_group",
                return_value=outer_group,
            ) as get_outer_group,
            mock.patch(
                "torch.distributed.get_process_group_ranks",
                return_value=[6, 2, 4, 0],
            ) as get_group_ranks,
            mock.patch.object(state, "build_fccl_replica_all_reduce_plans") as synthetic,
        ):
            plans = runtime._build_runtime_fccl_plans(plan)

        get_outer_group.assert_not_called()
        get_group_ranks.assert_not_called()
        synthetic.assert_not_called()
        self.assertEqual(len(plans), 1)
        self.assertEqual(plans[0].parent_ranks, tuple(range(8)))
        self.assertEqual(plans[0].survivor_ranks, (0, 1, 4, 5, 6, 7))

    def test_dense_warmup_binds_full_inner_and_outer_groups(self):
        args = SimpleNamespace(
            num_distributed_optimizer_instances=2,
            num_experts=None,
            sequence_parallel=False,
        )
        full_group = object()
        inner_group = object()
        outer_group = object()
        token = object()
        order = []
        names = {
            full_group: "dense_full",
            inner_group: "dense_inner",
            outer_group: "outer",
        }

        def all_reduce(value, group=None):
            self.assertIs(value, token)
            order.append("global" if group is None else names[group])

        def get_data_parallel_group(*, with_context_parallel, partial_data_parallel):
            self.assertTrue(with_context_parallel)
            return inner_group if partial_data_parallel else full_group

        with (
            mock.patch("torch.device", return_value=object()),
            mock.patch("torch.cuda.current_device", return_value=0),
            mock.patch("torch.zeros", return_value=token),
            mock.patch("torch.distributed.all_reduce", side_effect=all_reduce),
            mock.patch("torch.distributed.get_world_size", return_value=2),
            mock.patch(
                "torch.distributed.get_process_group_ranks",
                return_value=[0, 1],
            ),
            mock.patch("torch.cuda.synchronize", side_effect=lambda: order.append("sync")),
            mock.patch(
                "megatron.core.parallel_state.get_data_parallel_group",
                side_effect=get_data_parallel_group,
            ),
            mock.patch(
                "megatron.core.parallel_state.get_inter_distributed_optimizer_instance_group",
                return_value=outer_group,
            ),
            mock.patch.object(
                runtime,
                "_reset_bound_hsdp_collectives",
                create=True,
                side_effect=lambda: order.append("reset"),
            ),
            mock.patch.object(
                runtime,
                "_bind_next_hsdp_collective",
                create=True,
                side_effect=lambda: order.append("bind"),
            ),
        ):
            runtime._warmup_recovery_communicators(args)

        self.assertEqual(
            order,
            [
                "global",
                "reset",
                "bind",
                "dense_full",
                "bind",
                "dense_inner",
                "bind",
                "outer",
                "sync",
            ],
        )

    def test_moe_warmup_adds_expert_groups_and_deduplicates_shared_groups(self):
        args = SimpleNamespace(
            num_distributed_optimizer_instances=2,
            num_experts=4,
            sequence_parallel=False,
        )
        dense_full = object()
        dense_inner = object()
        outer = dense_inner
        expert_full = object()
        expert_inner = object()
        token = object()
        warmed = []
        names = {
            dense_full: "dense_full",
            dense_inner: "dense_inner",
            expert_full: "expert_full",
            expert_inner: "expert_inner",
        }

        def get_data_parallel_group(*, with_context_parallel, partial_data_parallel):
            self.assertTrue(with_context_parallel)
            return dense_inner if partial_data_parallel else dense_full

        def get_expert_data_parallel_group(
            *, check_initialized, partial_expert_data_parallel
        ):
            self.assertFalse(check_initialized)
            return expert_inner if partial_expert_data_parallel else expert_full

        with (
            mock.patch("torch.device", return_value=object()),
            mock.patch("torch.cuda.current_device", return_value=0),
            mock.patch("torch.zeros", return_value=token),
            mock.patch(
                "torch.distributed.all_reduce",
                side_effect=lambda value, group=None: warmed.append(
                    "global" if group is None else names[group]
                ),
            ),
            mock.patch("torch.distributed.get_world_size", return_value=2),
            mock.patch("torch.distributed.get_process_group_ranks", return_value=[0, 1]),
            mock.patch("torch.cuda.synchronize"),
            mock.patch(
                "megatron.core.parallel_state.get_data_parallel_group",
                side_effect=get_data_parallel_group,
            ),
            mock.patch(
                "megatron.core.parallel_state.get_inter_distributed_optimizer_instance_group",
                return_value=outer,
            ),
            mock.patch(
                "megatron.core.parallel_state.get_expert_data_parallel_group",
                side_effect=get_expert_data_parallel_group,
            ),
            mock.patch.object(runtime, "_reset_bound_hsdp_collectives", create=True),
            mock.patch.object(runtime, "_bind_next_hsdp_collective", create=True),
        ):
            runtime._warmup_recovery_communicators(args)

        self.assertEqual(
            warmed,
            ["global", "dense_full", "dense_inner", "expert_full", "expert_inner"],
        )

    def test_sequence_parallel_does_not_add_a_recovery_group(self):
        args = SimpleNamespace(
            num_distributed_optimizer_instances=2,
            num_experts=None,
            sequence_parallel=True,
        )
        full_group = object()
        inner_group = object()
        outer_group = object()

        with (
            mock.patch("torch.device", return_value=object()),
            mock.patch("torch.cuda.current_device", return_value=0),
            mock.patch("torch.zeros", return_value=object()),
            mock.patch("torch.distributed.all_reduce"),
            mock.patch("torch.distributed.get_world_size", return_value=2),
            mock.patch("torch.distributed.get_process_group_ranks", return_value=[0, 1]),
            mock.patch("torch.cuda.synchronize"),
            mock.patch(
                "megatron.core.parallel_state.get_data_parallel_group",
                side_effect=[full_group, inner_group],
            ),
            mock.patch(
                "megatron.core.parallel_state.get_inter_distributed_optimizer_instance_group",
                return_value=outer_group,
            ),
            mock.patch(
                "megatron.core.parallel_state.get_tensor_model_parallel_group"
            ) as tensor_group,
            mock.patch.object(runtime, "_reset_bound_hsdp_collectives", create=True),
            mock.patch.object(runtime, "_bind_next_hsdp_collective", create=True),
        ):
            runtime._warmup_recovery_communicators(args)

        tensor_group.assert_not_called()

    def test_recovery_resets_rerun_machine_for_fault_iteration_replay(self):
        machine = RerunStateMachine(mode=RerunMode.DISABLED)
        error_injector = machine.error_injector
        machine.state = RerunState.INITIAL_RUN
        machine.current_iteration = 6
        machine.first_iteration_complete = True
        machine.rerun_requested = True
        machine.checkpoint_requested = True
        machine.restart_again_requested = True
        machine.continue_requested = True
        machine.saved_state = {"rng": "stale"}
        machine.data_iterator_checkpoints = [{"position": 4}]
        machine.failed_validation_call = object()
        machine.initial_result = object()
        machine.injected_result = object()
        machine.saved_results = {"loss": object()}
        machine.validation_counts["loss"] = 1
        machine.suspicious_node = "stale-node"
        machine.suspicious_device = 7
        machine.large_value_counts = {"loss": 3}
        machine.max_values = {"loss": 4.0}

        with mock.patch.object(
            runtime,
            "get_rerun_state_machine",
            create=True,
            return_value=machine,
        ):
            runtime._reset_rerun_state_machine_for_recovery(iteration=5)

        self.assertEqual(machine.state, RerunState.NOT_RUNNING_YET)
        self.assertEqual(machine.current_iteration, 5)
        self.assertFalse(machine.rerun_requested)
        self.assertFalse(machine.checkpoint_requested)
        self.assertFalse(machine.restart_again_requested)
        self.assertFalse(machine.continue_requested)
        self.assertIsNone(machine.saved_state)
        self.assertIsNone(machine.data_iterator_checkpoints)
        self.assertIsNone(machine.failed_validation_call)
        self.assertIsNone(machine.initial_result)
        self.assertIsNone(machine.injected_result)
        self.assertEqual(machine.saved_results, {})
        self.assertEqual(dict(machine.validation_counts), {})
        self.assertIsNone(machine.suspicious_node)
        self.assertIsNone(machine.suspicious_device)
        self.assertEqual(machine.mode, RerunMode.DISABLED)
        self.assertIs(machine.error_injector, error_injector)
        self.assertTrue(machine.first_iteration_complete)
        self.assertEqual(machine.large_value_counts, {"loss": 3})
        self.assertEqual(machine.max_values, {"loss": 4.0})
        self.assertTrue(machine.should_run_forward_backward(None))
        self.assertEqual(machine.current_iteration, 6)

    def test_recover_resets_rerun_machine_after_state_restore(self):
        source = inspect.getsource(runtime.HsdpRecoveryManager.recover)

        restore = source.index("recovery_state.restore(")
        reset = source.index("_reset_rerun_state_machine_for_recovery(")
        refresh = source.index("self.refresh_training_hooks(")
        self.assertLess(restore, reset)
        self.assertLess(reset, refresh)

    def test_python_recovery_bypasses_fccl(self):
        source = inspect.getsource(runtime.HsdpRecoveryManager.recover)

        self.assertIn("_bypass_fccl_plan", source)

    def test_trigger_detection_does_not_wait_for_background_bypass(self):
        plan = state.build_forward_recovery_plan(
            generation=1,
            world_size=8,
            failed_ranks=(2, 3),
            num_distributed_optimizer_instances=4,
        )
        manager = object.__new__(runtime.HsdpRecoveryManager)
        manager.prepare_pending_request = mock.Mock(return_value=plan)
        manager.bypass_thread = mock.Mock()

        with mock.patch.object(state, "marker_exists", return_value=True):
            self.assertTrue(manager.has_triggered_request())

        manager.bypass_thread.join.assert_not_called()

    def test_recovery_model_parallel_cleanup_resets_global_memory_buffer(self):
        fake_parallel_state = SimpleNamespace(
            PARALLEL_GROUP_RANKS_MAP={},
            _GROUP_MAP={},
            _COMM_LOGS={},
            _GLOBAL_MEMORY_BUFFER=object(),
        )

        runtime._destroy_model_parallel_for_recovery(fake_parallel_state)

        self.assertIsNone(fake_parallel_state._GLOBAL_MEMORY_BUFFER)

    def test_recover_bypasses_before_synchronize_and_process_group_teardown(self):
        plan = state.build_forward_recovery_plan(
            generation=1,
            world_size=8,
            failed_ranks=(2, 3),
            num_distributed_optimizer_instances=4,
        )
        manager = object.__new__(runtime.HsdpRecoveryManager)
        manager.recovering_generation = None
        manager.args = mock.Mock(rank=0, use_tp_pp_dp_mapping=False)
        manager.current_to_original = tuple(range(8))
        manager.prepare_pending_request = mock.Mock(return_value=plan)
        manager.control_plane = mock.Mock()
        manager.control_plane.barrier.side_effect = RuntimeError("barrier stop")
        order = []

        with (
            mock.patch.object(state, "marker_exists", return_value=True),
            mock.patch.object(state, "log"),
            mock.patch.object(
                runtime,
                "_acknowledge_hsdp_recovery",
                side_effect=lambda *_args, **_kwargs: order.append("acknowledge"),
                create=True,
            ),
            mock.patch.object(
                runtime,
                "_bypass_fccl_plan",
                side_effect=lambda *_args, **_kwargs: order.append("bypass"),
            ),
            mock.patch(
                "torch.cuda.synchronize",
                side_effect=lambda: order.append("synchronize"),
            ),
            mock.patch.object(
                runtime,
                "_destroy_model_parallel_for_recovery",
                side_effect=lambda *_args: order.append("clear_model_parallel"),
            ),
            mock.patch("torch.distributed.is_initialized", return_value=True),
            mock.patch(
                "torch.distributed.distributed_c10d._abort_process_group",
                side_effect=lambda: order.append("abort_process_groups"),
            ),
            mock.patch(
                "torch.distributed.destroy_process_group",
                side_effect=AssertionError(
                    "failure recovery must abort, not gracefully destroy, process groups"
                ),
            ),
            mock.patch.object(runtime, "_clear_device_mesh_cache"),
        ):
            with self.assertRaisesRegex(RuntimeError, "barrier stop"):
                manager.recover(
                    recovery_state=mock.Mock(),
                    model=mock.Mock(),
                    optimizer=mock.Mock(),
                    opt_param_scheduler=mock.Mock(),
                )

        self.assertEqual(
            order[:5],
            [
                "acknowledge",
                "bypass",
                "synchronize",
                "clear_model_parallel",
                "abort_process_groups",
            ],
        )

    def test_acknowledgement_failure_stops_before_bypass(self):
        plan = state.build_forward_recovery_plan(
            generation=1,
            world_size=8,
            failed_ranks=(2, 3),
            num_distributed_optimizer_instances=4,
        )
        manager = object.__new__(runtime.HsdpRecoveryManager)
        manager.recovering_generation = None
        manager.args = mock.Mock(rank=0, use_tp_pp_dp_mapping=False)
        manager.current_to_original = tuple(range(8))
        manager.prepare_pending_request = mock.Mock(return_value=plan)
        manager.control_plane = mock.Mock()
        manager.control_plane.barrier.side_effect = RuntimeError(
            "recovery progressed without acknowledgement"
        )

        with (
            mock.patch.object(state, "marker_exists", return_value=True),
            mock.patch.object(state, "log"),
            mock.patch.object(
                runtime,
                "_acknowledge_hsdp_recovery",
                side_effect=RuntimeError("ack failed"),
                create=True,
            ),
            mock.patch.object(runtime, "_bypass_fccl_plan") as bypass,
        ):
            with self.assertRaisesRegex(RuntimeError, "ack failed"):
                manager.recover(
                    recovery_state=mock.Mock(),
                    model=mock.Mock(),
                    optimizer=mock.Mock(),
                    opt_param_scheduler=mock.Mock(),
                )

        bypass.assert_not_called()


if __name__ == "__main__":
    unittest.main()
