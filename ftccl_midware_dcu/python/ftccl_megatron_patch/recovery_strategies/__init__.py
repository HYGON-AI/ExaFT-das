# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Built-in strategy registration; CAR has no fixed candidate list."""


def register_defaults(registry):
    from .checkpoint import CheckpointStrategy
    from .bypass import BypassStrategy
    from .migration import MigrationStrategy

    registry.register_strategy("checkpoint", CheckpointStrategy())
    registry.register_strategy("bypass", BypassStrategy())
    registry.register_strategy("migration", MigrationStrategy())
