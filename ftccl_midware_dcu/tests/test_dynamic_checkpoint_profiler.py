# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Check window accounting and commit-gated durability without DCUs."""

from collections import namedtuple
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import mock_open, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] /
                       "python/ftccl_megatron_patch/recovery_strategies/Dynamic_Checkpoint"))
from profiler import _observed_buffers, _request_values, profile_from_environment, read_events, summarize


S = 1_000_000_000


def event(kind, *, rank=0, world=1, host="node", **fields):
    return dict(event=kind, rank=rank, world=world, run="test", generation=0,
                host=host, wall_ns=1, **fields)


class ProfilerTest(unittest.TestCase):
    def test_separate_foreground_queue_write_and_backpressure(self):
        result = _request_values(dict(
            foreground=dict(start=0, end=10*S, ok=True),
            blocked=[dict(start=S, end=4*S), dict(start=3*S, end=5*S)],
            submit=dict(start=4*S, end=8*S, preload=True, writer=True),
            preload_begin=dict(at=7*S),
            write_end=dict(start=9*S, end=13*S, ok=True),
        ))
        self.assertEqual(result, {"D": 4, "Q": 3, "W": 4, "B": 6, "T_foreground": 10})

    def test_writerless_and_no_foreground_queue_wait(self):
        foreground = dict(start=0, end=3*S, ok=True)
        self.assertEqual(_request_values({
            "foreground": foreground, "submit": {"writer": False},
        }), {"D": 3, "B": 0, "T_foreground": 3})
        result = _request_values(dict(
            foreground=foreground, submit=dict(start=S, end=2*S, preload=False, writer=True),
            write_begin=dict(at=5*S), write_end=dict(start=5*S, end=6*S, ok=True),
        ))
        self.assertEqual(result, {"D": 3, "B": 0, "Q": 4, "W": 1, "T_foreground": 3})

    def test_foreground_costs_follow_one_rank_per_request(self):
        events = []
        for rank, end, wait in ((0, 10, 2), (1, 9, 7)):
            for name, fields in (
                ("foreground", {"start": 0, "end": end*S, "ok": True}),
                ("blocked", {"start": S, "end": (1+wait)*S}),
                ("submit", {"writer": False}),
            ):
                events.append(event(name, rank=rank, world=2, request="4", **fields))
        values = summarize(events)["job"]
        self.assertEqual([values[name]["value"] for name in ("D", "B", "T_foreground")], [8, 2, 10])

    def test_unobserved_preload_does_not_assume_no_blocking(self):
        result = _request_values({
            "foreground": {"start": 0, "end": 3*S, "ok": True},
            "submit": {"writer": True, "preload": True},
        })
        self.assertEqual(result, {"T_foreground": 3})

    def test_finalize_records_poll_and_drain_without_changing_callback_order(self):
        calls = []

        class Request(namedtuple("AsyncRequest", ["finalize_fns"])):
            def add_finalize_fn(self, callback):
                self.finalize_fns.append(callback)

        class Queue:
            outstanding = ()

            def get_num_unfinalized_calls(self):
                return len(self.outstanding)

            def schedule_async_request(self, request):
                self.outstanding = tuple(request.finalize_fns)
                return 1

            def maybe_finalize_async_calls(self, blocking=False, no_dist=False):
                if not blocking:
                    return []
                for callback in self.outstanding:
                    callback()
                self.outstanding = ()
                return [1]

        class Manager:
            def load(self, context):
                return (0, 0)

        class Writer:
            _shm_tensor_cache = {}

            def prepare_write_data(self):
                pass

        class Caller:
            def schedule_async_call(self, request):
                pass

            def is_current_async_call_done(self, blocking=False, no_dist=False):
                return True

        queue = Queue()
        request = Request([lambda: calls.append("native publish")])

        def save(state):
            return queue.schedule_async_request(request)

        modules = [
            SimpleNamespace(train_step=lambda global_state: None, save_checkpoint_and_time=save),
            SimpleNamespace(save_checkpoint=save, DefaultCheckpointManager=Manager, FileSystemWriterAsync=Writer),
            SimpleNamespace(PersistentAsyncCaller=Caller, AsyncCallsQueue=Queue, sleep=lambda seconds: None),
        ]
        state = SimpleNamespace(train_state=SimpleNamespace(step=2))
        with TemporaryDirectory() as path, patch.dict("os.environ", {"FTCCL_DYNAMIC_PROFILE_DIR": path}):
            with patch("profiler.import_module", side_effect=modules):
                with profile_from_environment():
                    self.assertEqual(modules[0].save_checkpoint_and_time(state), 1)
                    self.assertEqual(queue.maybe_finalize_async_calls(), [])
                    self.assertEqual(queue.maybe_finalize_async_calls(blocking=True), [1])
            rows = read_events(path)
        self.assertEqual(calls, ["native publish"])
        self.assertIs(modules[0].save_checkpoint_and_time, save)
        finalize = [row for row in rows if row["event"] == "finalize"]
        self.assertEqual([(row["scope"], row["completed"]) for row in finalize], [("poll", []), ("drain", [1])])
        publish, commit = (next(row for row in rows if row["event"] == name) for name in ("publish_begin", "commit"))
        self.assertEqual(publish["request"], commit["request"])
        self.assertLessEqual(publish["at"], commit["at"])

    def test_queue_does_not_advance_durable_step(self):
        events = [event("load", step=2),
                  event("step", step=4, start=S, end=2*S, eligible=True),
                  event("submit", request="4", start=2*S, end=3*S, writer=True, preload=False),
                  event("write_end", request="4", start=3*S, end=4*S, ok=True)]
        values = summarize(events)["job"]
        self.assertEqual(values["A"]["value"], 2)
        self.assertEqual(values["k_durable"]["value"], 2)
        self.assertFalse(values["I"]["valid"])
        events.append(event("commit", request="4", step=4, durable=True))
        self.assertEqual(summarize(events)["job"]["A"]["value"], 0)

    def test_host_storages_deduplicate_and_missing_rank_is_unknown(self):
        records = [event("memory", rank=rank, world=2, request="2", observed=True,
                         shm={"shm:1:22:0": 12}, inflight={"shm:1:22:0": 12}, budget_bytes=20-rank)
                   for rank in (0, 1)]
        self.assertFalse(summarize(records[:1])["job"]["M"]["valid"])
        values = summarize(records)["job"]
        self.assertEqual(values["M"]["value"], 12)
        self.assertEqual(values["inflight"]["value"], 12)
        self.assertEqual(values["C"]["value"], 19)
        records[-1]["host"] = "node-2"
        self.assertEqual(summarize(records)["job"]["M"]["value"], 24)

    def test_writer_overlap_window_excludes_warmup(self):
        events = [event("step", step=1, start=0, end=9*S, eligible=False),
                  event("step", step=2, start=9*S, end=11*S, eligible=True),
                  event("step", step=3, start=12*S, end=15*S, eligible=True),
                  event("write_end", request="2", start=11*S, end=14*S, ok=True)]
        values = summarize(events)["job"]
        self.assertEqual(values["tau"]["value"], 2)
        self.assertEqual(values["I"]["value"], 1)
        self.assertFalse(summarize(events, window=1)["job"]["I"]["valid"])

    def test_reused_shm_stays_inflight_for_the_current_request(self):
        def shared_tensor(pointer, size):
            storage = SimpleNamespace(device=SimpleNamespace(type="cpu"),
                                      data_ptr=lambda: pointer, nbytes=lambda: size)
            return SimpleNamespace(untyped_storage=lambda: storage, is_shared=lambda: True)

        mappings = ("1000-1100 rw-s 00000000 00:01 42 /dev/shm/a\n"
                    "2000-2100 rw-s 00000000 00:01 43 /dev/shm/b\n")
        cache = {"reused": ([], [shared_tensor(0x1000, 128)]),
                 "reserved": ([], [shared_tensor(0x2000, 256)])}
        writer = SimpleNamespace(cached_tensor_data=None, uncached_tensor_data=None, byte_io_data=None,
                                 consistent_data_identifier=SimpleNamespace(key="reused"))
        with patch("builtins.open", mock_open(read_data=mappings)):
            reserved, inflight, observed = _observed_buffers(writer, cache)
        self.assertTrue(observed)
        self.assertEqual(sum(reserved.values()), 384)
        self.assertEqual(inflight, {"shm:00:01:42:0": 128})


if __name__ == "__main__":
    unittest.main()
