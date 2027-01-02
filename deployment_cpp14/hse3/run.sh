#!/usr/bin/env bash
# Original guarded HSE2 hardware launch, followed by strictly offline HSE3 replay.
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 hse3/collect.py run "$@"
