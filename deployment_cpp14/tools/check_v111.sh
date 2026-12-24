#!/usr/bin/env bash
# Offline only. Never opens a physical serial port.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset NMPC_V111_SCALE NMPC_V111_BIAS
export NMPC_PROFILE=V11 STATE_ESTIMATOR=ekf
python3 tools/restore_v11.py --check
cmake -S . -B build -DBUILD_FIXED_NMPC=ON -DNMPC_CASADI_ABI=1
cmake --build build --target hardware_runner replay_ground test_heading_trial test_ground_estimator test_telemetry ground_closed_loop -j2
build/test_heading_trial models
build/test_ground_estimator examples/compact_refs_420x240_footprint_extended/references/{A,B,C,D}_*.csv
build/test_telemetry
export HARDWARE_RUNNER="$PWD/build/hardware_runner"
export NMPC_V111_SCALE=1.014
for route in A B C D; do
  bash tools/check_ground_estimator.sh ekf "$route"
done
echo "V11.1 PTY passed A-D. No physical device used."
