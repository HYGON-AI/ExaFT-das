"""Runtime integration for Megatron training and the ExaFT launchers."""

import os

from . import state

def install():
    if not state.enabled():
        if "EXAFT_ENABLE" in os.environ and not state._env_flag("EXAFT_ENABLE"):
            os.environ["EXAFT_BYPASS_ENABLE"] = "0"
            os.environ["EXAFT_DETECT_ENABLE"] = "0"
        return
    if "EXAFT_ENABLE" in os.environ:
        # Legacy callers without the public switch keep their mode selection.
        os.environ.setdefault("EXAFT_RECOVERY_MODE", "hsdp")
        for name, mpi_name in (("RANK", "OMPI_COMM_WORLD_RANK"),
                               ("LOCAL_RANK", "OMPI_COMM_WORLD_LOCAL_RANK"),
                               ("WORLD_SIZE", "OMPI_COMM_WORLD_SIZE")):
            if mpi_name in os.environ:
                os.environ.setdefault(name, os.environ[mpi_name])
    # The supervisor imports the migration protocol without loading Megatron.
    from .installer import install as install_runtime

    install_runtime()

__all__ = ["install"]
