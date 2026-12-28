#!/usr/bin/env python3
"""Report a fully committed update boundary to the inner Slurm node injector."""

import importlib
import inspect
import json
import os
from pathlib import Path
import runpy
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch


def main():
    entry, *argv = sys.argv[1:]
    root = Path(argv[-1])
    request = json.loads((root / "request.json").read_text())
    slot = request["slot"]
    os.environ.update(RANK=str(slot["rank"]), LOCAL_RANK="0", WORLD_SIZE=str(request["world"]))
    inject_step = int(os.environ.get("WS_INJECT_STEP", "3"))
    import transformer_engine.pytorch

    # Use the previously validated gfx936 Apex optimizer in both arms.
    sys.modules["transformer_engine.pytorch.optimizers"] = None
    import torch
    torch.use_deterministic_algorithms(True)
    from megatron.bridge.training import checkpointing as ckpt
    from megatron.core.optimizer import Adam
    from nvidia_resiliency_ext.checkpointing.async_ckpt import state_dict_saver

    experiments = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(experiments / "dynamic_checkpoint"))
    from verify_case import state_digest
    sys.path.insert(0, str(experiments / "cm32"))
    from experiment.capture import Capture
    from experiment.libraries import is_middleware, mapped_libraries

    def log(name, **data):
        generation_dir = Path(os.getenv("EXAFT_WORKER_DIR", root))
        with (generation_dir / "audit.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(event=name, ns=time.time_ns(), pid=os.getpid(), **data),
                                    allow_nan=False) + "\n")

    class CheckpointMetadataGroup(state_dict_saver._DistWrapper):
        def gather_object(self, obj):
            # On 128 HCUs the coordinator stalls in the RCCL gather of Python objects.
            # Use the existing world ring for NVRx plans and receipts only.
            if not self.use_dist or self.get_world_size() != 256:
                return super().gather_object(obj)
            start = time.time_ns()
            items = self.all_gather_object(obj)
            log("metadata_all_gather", count=len(items), start_ns=start, kind=type(obj).__name__)
            return items if self.is_coordinator else None

    def snapshot(ctx, action):
        components = getattr(ctx.optimizer, "chained_optimizers", None) or [ctx.optimizer]
        optimizer = [dict(metadata=c.state_dict(), state=c.optimizer.state_dict()["state"],
                          parameters=c.get_parameters()) for c in components]
        # Keep the original key in the digest so archived RNG checks remain comparable.
        rng = dict(python=ckpt.random.getstate(), numpy=ckpt.np.random.get_state(),
                   torch=torch.get_rng_state(), dcu=torch.cuda.get_rng_state(),
                   tracker=ckpt.tensor_parallel.get_cuda_rng_tracker().get_states())
        state = ctx.state.train_state
        log(action, step=state.step, samples=state.consumed_train_samples,
            model=state_digest([model.state_dict() for model in ctx.model]),
            optimizer=state_digest(optimizer), scheduler=state_digest(ctx.opt_param_scheduler.state_dict()),
            rng=state_digest(rng))

    manager = ckpt.DefaultCheckpointManager
    native_save, native_load = manager.save, manager.load

    def save(self, ctx, callback_manager):
        step = ctx.state.train_state.step
        if step >= 12:
            # Check the previous global commit before the next full snapshot.
            ckpt.maybe_finalize_async_save(ctx.state, ctx.state.cfg.checkpoint, blocking=True)
            if slot["rank"] == 0:
                folder = root.parent / "checkpoints"
                assert folder.resolve() == folder and folder.parent.name == "train"
                assert int((folder / "latest_checkpointed_iteration.txt").read_text()) == step - 4
                assert (folder / f"iter_{step-4:07d}" / ".metadata").is_file()
            torch.distributed.barrier()
        snapshot(ctx, "save")
        return native_save(self, ctx, callback_manager)

    def load(self, ctx):
        result = native_load(self, ctx)
        snapshot(ctx, "load")
        return result

    manager.save = save
    manager.load = load
    train = importlib.import_module("megatron.bridge.training.train")
    pretrain = importlib.import_module("megatron.bridge.training.pretrain")
    train_loop = pretrain.train
    signature = inspect.signature(train.training_log)

    def digest(tensor):
        # Compare raw bits on device, without synchronizing incomplete collectives.
        x = tensor.detach().view(torch.int32).reshape(-1)
        width = 256 if x.numel() % 256 == 0 else 1
        return x.view(-1, width).sum(0, dtype=torch.int64)

    pending = []
    reduced = []
    full_hashes = []

    def observe(capture, training_log, *args, **kwargs):
        call = signature.bind(*args, **kwargs).arguments
        state = call["global_state"]
        step = state.train_state.step
        loss = call["loss_dict"].get("lm loss")
        torch.cuda.synchronize()
        import hashlib
        def checksum(x):
            return hashlib.sha256(x.cpu().contiguous().numpy()).hexdigest()
        log("reduce", step=step, buckets=[(n, checksum(a),checksum(b)) for n,a,b in reduced],
            exact=list(full_hashes))
        full_hashes.clear()
        reduced.clear()
        opt = context.optimizer
        parts = getattr(opt, "chained_optimizers", None) or [opt]
        names = {p: name for model in context.model for name,p in model.named_parameters()}
        trace = []
        for part in parts:
            for p,(gi,pi) in part.model_param_group_index_map.items():
                main = part.optimizer.param_groups[gi]["params"][pi]
                tensors = part._get_main_param_and_optimizer_states(p)
                if main.grad is not None:
                    tensors["grad"] = main.grad
                for kind,x in tensors.items():
                    if x.dtype == torch.float32:
                        trace.append((names[p]+"/"+kind,x.numel(),digest(x)))
        if trace:
            flat = torch.cat([a for _,_,a in trace]).cpu().numpy()
            start, fields = 0, []
            for key,n,a in trace:
                fields.append([key,n,hashlib.sha256(flat[start:start+a.numel()]).hexdigest()])
                start += a.numel()
            log("dp_trace",step=step,fields=fields)
        log("update", step=step, samples=state.train_state.consumed_train_samples,
            skipped=int(call["skipped_iter"]), loss=loss.item() if loss is not None else None)
        receipt = capture.finish(step)
        if receipt:
            log("raw_saved", step=step, **receipt)
        if int(os.environ["EXAFT_GENERATION"]) == 0 and step == inject_step:
            ckpt.maybe_finalize_async_save(state, state.cfg.checkpoint, blocking=True)
            torch.distributed.barrier()
            if slot["rank"] == 248:
                from exaft_megatron_patch.recovery_strategies.Warm_Standby.protocol import publish
                source = json.loads((root.parent / "committed.json").read_text())
                if (source["step"], source["job"], source["world"], source["generation"]) != (
                        inject_step-1, slot["job"], 256, 0):
                    raise RuntimeError("node fault requires a global commit")
                publish(root / "boundary.json", dict(host=slot["host"], job=slot["job"],
                        step=step, committed=source["step"], ns=time.time_ns()), once=True)
            if slot["host"] == os.environ["WS_PEER"]:
                # Hold only B at this completed update. The host injector takes B DOWN.
                # A stays in ExaFT's existing rejoin barrier, with no pending device collective.
                log("await_node_down",step=step)
                time.sleep(200)
                raise TimeoutError("private Slurm did not fence this node")
        return training_log(*args, **kwargs)

    context = None

    def audited_train(*args, **kwargs):
        nonlocal context
        params = inspect.signature(train_loop).bind(*args, **kwargs).arguments
        from megatron.core.distributed import param_and_grad_buffer as buffers
        from megatron.core import parallel_state
        context = SimpleNamespace(model=params["model"], optimizer=params["optimizer"],
                                  opt_param_scheduler=params["scheduler"], state=params["global_state"])
        cfg = context.state.cfg.ddp
        fn = buffers.dist_reduce_scatter_func
        group = torch.distributed.get_process_group_ranks(parallel_state.get_data_parallel_group())
        libs = mapped_libraries(Path("/proc/self/maps").read_text(), "librccl.so")
        flags = [cfg.average_in_collective,cfg.reduce_scatter_with_fp32_accumulation,cfg.grad_reduce_in_fp32]
        generation = int(os.environ["EXAFT_GENERATION"])
        log("config", flags=flags, dp=group, libraries=libs, impl=fn.__name__, host=slot["host"],
            rank=slot["rank"], device=slot["device"], generation=generation)
        assert flags == [False,os.environ["WS_ACCUM"]=="true",True] and cfg.use_distributed_optimizer
        assert len(group)==32 and any("librccl.so" in x for x in libs)
        assert any(is_middleware(path) for path in libs) == (os.environ["WS_CASE"]!="native")
        assert (fn.__name__ == "reduce_scatter_with_fp32_accumulation") == flags[1]
        def traced(out, inp, *a, **kw):
            capture.before_reduce(len(pending), inp, out)
            if capture.step in (1, 9):
                full_hashes.append([state_digest(inp)])
            pending.append((inp.numel(),digest(inp),out))
            return fn(out, inp, *a, **kw)
        pending.clear()
        reduced.clear()
        original_step = context.optimizer.step
        def traced_step(*a,**kw):
            capture.after_reduce(pending)
            for row, (_, _, out) in zip(full_hashes, pending):
                row.append(state_digest(out))
            reduced.extend((n, x, digest(y)) for n, x, y in pending)
            pending.clear()
            return original_step(*a,**kw)
        if int(os.environ["EXAFT_GENERATION"]) == 0:
            snapshot(context, "initial")
        native_log = train.training_log
        with Capture(context, slot, group, flags, "/ws-traces", generation) as capture, \
             patch.object(context.optimizer, "step", traced_step), \
             patch.object(buffers, "dist_reduce_scatter_func", traced), \
             patch.object(train, "training_log", lambda *a, **kw: observe(capture, native_log, *a, **kw)):
            return train_loop(*args, **kwargs)

    pretrain.train = audited_train
    import megatron.core
    log("optimizer", module=Adam.__module__, bridge=ckpt.__file__, core=megatron.core.__file__)
    sys.argv = [entry, *argv]
    with patch.object(state_dict_saver, "_DistWrapper", CheckpointMetadataGroup):
        runpy.run_path(entry, run_name="__main__")


if __name__ == "__main__":
    main()
