#!/usr/bin/env bash
set -euo pipefail
exec python3 -u /opt/validation/tests/dynamic_checkpoint_observer.py "$@"
