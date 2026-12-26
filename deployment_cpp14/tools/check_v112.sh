#!/usr/bin/env bash
# Isolated offline checks, then optional sequential PTY. No physical device.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset NMPC_V112_SHADOW NMPC_V111_BIAS NMPC_V111_SCALE
cmake -S . -B build -DBUILD_FIXED_NMPC=ON -DNMPC_CASADI_ABI=1
cmake --build build --target hardware_runner replay_ground test_ground_estimator -j2
g++ -std=c++14 -O2 -Iinclude tests/check_v112.cpp src/{ground_estimator,hardware_control,telemetry}.cpp -o build/check_v112
build/check_v112
build/test_ground_estimator examples/compact_refs_420x240_footprint_extended/references/{A,B,C,D}_*.csv
echo "V11.2 offline unit checks passed"
if [[ ${1:-} == --pty ]]; then
  export NMPC_V112_SHADOW=0.967
  bash tools/check_v111.sh
fi
