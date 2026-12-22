# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Use Megatron Bridge's native checkpoint manager with NVRx CPU SHM staging."""

from contextlib import contextmanager, nullcontext
import logging
import os
from pathlib import Path
import runpy
import sys

from megatron.bridge.training import checkpointing
from megatron.bridge.utils.instantiate_utils import target_allowlist

from ...bridge_checkpoint import cpu_shm_checkpointing, preserve_resume_data_rng
from .controller import BridgeControl, bridge_hooks
from .profiler import profile_from_environment
from .recovery import CONFIG_ENV, CONTROL_ENV, generation, restore_overrides, write_record
from .risk_model import RiskHistory

logger = logging.getLogger(__name__)


class DynamicCheckpointManager(checkpointing.DefaultCheckpointManager):
    """Bridge's native manager with the Dynamic_Checkpoint mode validated at startup."""

    def __init__(self, checkpoint_config):
        if not (
            checkpoint_config.ckpt_format == "torch_dist"
            and checkpoint_config.async_save
            and checkpoint_config.use_persistent_ckpt_worker
            and checkpoint_config.async_ckpt_use_cpu_shm
        ):
            raise ValueError("Dynamic_Checkpoint requires torch_dist and a persistent CPU SHM async worker.")
        if (CONTROL_ENV in os.environ or os.environ.get(CONFIG_ENV)) and (
            checkpoint_config.most_recent_k in (0, 1) or checkpoint_config.save_retain_interval is not None
            or checkpoint_config.non_persistent_save_interval
        ):
            raise ValueError("Dynamic_Checkpoint recovery requires at least two persistent checkpoint slots.")
        super().__init__(checkpoint_config)
        logger.info("Dynamic_Checkpoint native manager active (save_interval=%s)", checkpoint_config.save_interval)


@contextmanager
def _generation_rendezvous():
    from torch.distributed import PrefixStore, distributed_c10d

    native_rendezvous = distributed_c10d.rendezvous
    attempt = generation()
    prefix = f"ftccl-dynamic/{os.environ['TORCHELASTIC_RUN_ID']}/{attempt}"

    def rendezvous(*args, **kwargs):
        # Elastic workers share the agent's TCPStore across process generations.
        for store, rank, world_size in native_rendezvous(*args, **kwargs):
            yield PrefixStore(prefix, store), rank, world_size

    distributed_c10d.rendezvous = rendezvous
    try:
        logger.info("Dynamic_Checkpoint worker store scoped to generation %s", attempt)
        yield
    finally:
        distributed_c10d.rendezvous = native_rendezvous


def run_bridge_recipe(recipe: Path, recipe_args: list[str]) -> None:
    """Run a Bridge recipe that accepts checkpoint dot-list overrides."""
    manager = f"{DynamicCheckpointManager.__module__}.{DynamicCheckpointManager.__name__}"
    target_allowlist.add_exact(manager)
    directory = os.environ.get(CONTROL_ENV)
    root = Path(directory) if directory else None
    control = BridgeControl.from_environment()
    risk_history = (RiskHistory(control.config.cluster_manager)
                    if control is not None and control.config.cluster_manager is not None else None)
    native_schedule = checkpointing.schedule_async_save

    def schedule(state, request):
        import torch.distributed as dist
        from megatron.bridge.training.utils.checkpoint_utils import get_checkpoint_name

        step = state.train_state.step
        checkpoint_path = Path(get_checkpoint_name(state.cfg.checkpoint.save, step)).resolve()
        if control is not None:
            request.add_finalize_fn(lambda: control.publish(step, checkpoint_path))
        if root is not None and dist.get_rank() == 0:
            record = {"step": step, "directory": str(checkpoint_path),
                      "world_size": dist.get_world_size(), "generation": generation()}
            request.add_finalize_fn(lambda: write_record(root / "latest-committed.json", record))
        return native_schedule(state, request)

    previous_argv = sys.argv
    sys.argv = [
        str(recipe),
        *recipe_args,
        f"checkpoint.custom_manager_class={manager}",
        "checkpoint.ckpt_format=torch_dist",
        "checkpoint.async_save=true",
        "checkpoint.use_persistent_ckpt_worker=true",
        "checkpoint.async_ckpt_use_cpu_shm=true",
        *(restore_overrides(root) if root is not None else []),
    ]
    if root is not None or control is not None:
        checkpointing.schedule_async_save = schedule
    rendezvous = _generation_rendezvous() if root is not None else nullcontext()
    try:
        with (cpu_shm_checkpointing(), preserve_resume_data_rng(), rendezvous,
              profile_from_environment(risk_history=risk_history,
                                       exposure_every_steps=control.config.evaluate_every_steps if control else 1),
              bridge_hooks(control)):
            runpy.run_path(str(recipe), run_name="__main__")
    finally:
        if control is not None and control.risk_source is not None:
            control.risk_source.close()
        checkpointing.schedule_async_save = native_schedule
        sys.argv = previous_argv
