#!/usr/bin/env bash
# Offline only. Optional PTY uses the original V11.3 timing test, fixed A.
set -euo pipefail
cd "$(dirname "$0")/.."
unset NMPC_V111_SCALE NMPC_V112_SHADOW NMPC_V113_SHADOW HARDWARE_RUNNER REPLAY_GROUND NMPC_V111_BIAS NMPC_V114E NMPC_V113_YAW_TEST START_POSE NMPC_HSE2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
rm -f build/hse2_pty.sha256 build/hse2_hardware_pty.sha256
bash tools/check_v112.sh
python3 tools/restore_v11.py --check
python3 tests/test_controller_config.py
g++ -std=c++14 -O2 -Wall -Wextra -Iinclude tests/hse2_replay.cpp -o build/hse2_replay
g++ -std=c++14 -O2 -Wall -Wextra -Iinclude tests/test_hse_timing.cpp -o build/test_hse_timing
build/test_hse_timing "$(mktemp build/hse_log_XXXXXXXX)"
g++ -std=c++14 -O2 -Wall -Wextra -Iinclude tests/test_hse2_hardware.cpp -o build/test_hse2_hardware
build/test_hse2_hardware
g++ -std=c++14 -O2 -Wall -Wextra -Iinclude tests/test_hse2_goal.cpp -o build/test_hse2_goal
build/test_hse2_goal
python3 tests/test_campaign_v1154.py
python3 tools/audit_hse2.py
python3 tools/single_hse2.py
if [[ ${1:-} == --pty ]]; then
  python3 tools/pty_hse2.py
  python3 tools/pty_hse2.py --capture
  sha256sum build/hardware_runner build/hse2_replay > build/hse2_pty.sha256
  cp build/hse2_pty.sha256 build/hse2_hardware_pty.sha256
  echo "HSE2 isolated + V11 capture fixed A PTY PASS"
fi
