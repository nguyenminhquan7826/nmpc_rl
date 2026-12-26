#!/usr/bin/env bash
# Offline only. Run on the Pi before testing on the ground.
set -euo pipefail
cd "$(dirname "$0")/.."
unset NMPC_V113_SHADOW NMPC_V112_SHADOW NMPC_V111_BIAS NMPC_V111_SCALE
unset HARDWARE_RUNNER REPLAY_GROUND
bash tools/check_v112.sh
python3 tools/restore_v11.py --check
python3 tools/check_v113.py
