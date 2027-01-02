#!/usr/bin/env bash
# Offline only. --pty-x2 also checks all four modes individually on route A.
set -euo pipefail
cd "$(dirname "$0")/.."
unset NMPC_V111_SCALE NMPC_V112_SHADOW NMPC_V113_SHADOW HARDWARE_RUNNER REPLAY_GROUND NMPC_V111_BIAS NMPC_V114E NMPC_V113_YAW_TEST START_POSE NMPC_HSE2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset NMPC_HSE2_CTE_X2 NMPC_HSE2_GEOMETRY
geometry_modes=(fixed actor_adapt critic_adapt full_adapt)
if [[ ${1:-} == --pty-geometry ]]; then
  if (( $# > 2 )); then echo "Usage: $0 --pty-geometry [mode]"; exit 2; fi
  if (( $# == 2 )); then
    case "$2" in fixed|actor_adapt|critic_adapt|full_adapt) geometry_modes=("$2");;
      *) echo "Unknown geometry mode: $2"; exit 2;;
    esac
  fi
fi
for mode in "${geometry_modes[@]}"; do
  rm -f "build/hse2_geometry_${mode}_pty.sha256"
done
rm -f build/hse2_1155a_{fixed,actor_adapt,critic_adapt,full_adapt}_pty.sha256
rm -f build/hse2_x2_{fixed,actor_adapt,critic_adapt,full_adapt}_pty.sha256 build/hse2_x2_pty.sha256 build/hse2_pty.sha256 build/hse2_hardware_pty.sha256
source tools/hse2_manifest.sh
python3 tools/restore_v11.py --check
bash tools/check_v112.sh
cmake --build build --target v1159_solver_probe -j2
python3 v1159/test_v1159.py
g++ -std=c++14 -O2 -Wall -Wextra -Iinclude tests/test_hse_async.cpp src/{hardware_control,telemetry}.cpp -o build/test_hse_async
build/test_hse_async
g++ -std=c++14 -O2 -Iinclude tests/test_servo1155.cpp src/{hardware_control,telemetry}.cpp -o build/test_servo1155
build/test_servo1155

g++ -std=c++14 -O2 -Iinclude tests/test_heading_trial.cpp src/{ground_estimator,hardware_control,telemetry}.cpp -o build/test_heading_config
build/test_heading_config models
echo "PASS V11 native parameter checks for all four modes"
g++ -std=c++14 -O2 -Iinclude tests/test_v11_weights.cpp src/{online_ac,online_controller}.cpp -o build/test_v11_weights
build/test_v11_weights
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
if [[ ${1:-} == --pty || ${1:-} == --pty-x2 ]]; then
  before=$(hse2_digest)
  python3 tools/pty_hse2.py --capture
  for mode in fixed actor_adapt critic_adapt full_adapt; do
    python3 tools/pty_hse2.py --mode "$mode"
    current=$(hse2_digest)
    [[ "$before" == "$current" ]] || { echo "Inputs changed during PTY"; exit 1; }
    printf '%s\n' "$current" > "build/hse2_1155a_${mode}_pty.sha256"
    echo "PASS V1155A A $mode corridor 5 cm PTY"
  done
  python3 tools/restore_v11.py --check
  after=$(hse2_digest)
  [[ "$before" == "$after" ]] || { echo "Inputs changed during PTY"; exit 1; }
  printf '%s\n' "$after" > build/hse2_pty.sha256
  cp build/hse2_pty.sha256 build/hse2_hardware_pty.sha256
  if [[ $1 == --pty-x2 ]]; then
    for mode in fixed actor_adapt critic_adapt full_adapt; do
      NMPC_HSE2_CTE_X2=1 python3 tools/pty_hse2.py --mode "$mode"
      current=$(hse2_digest)
      [[ "$before" == "$current" ]] || { echo "Inputs changed during PTY"; exit 1; }
      cp build/hse2_pty.sha256 "build/hse2_x2_${mode}_pty.sha256"
      echo "PASS HSE2 A $mode corridor 10 cm PTY"
    done
  fi
  echo "V1155A HSE2 A four modes + legacy capture PTY PASS"
fi

if [[ ${1:-} == --pty-geometry ]]; then
  python3 tools/single_hse2.py --geometry
  before=$(hse2_digest)
  for mode in "${geometry_modes[@]}"; do
    NMPC_HSE2_GEOMETRY=1 python3 tools/pty_hse2.py --mode "$mode"
    python3 tools/restore_v11.py --check
    after=$(hse2_digest)
    [[ "$before" == "$after" ]] || { echo "Inputs changed during geometry PTY"; exit 1; }
    printf '%s\n' "$after" > "build/hse2_geometry_${mode}_pty.sha256"
    echo "PASS V1155D geometry A $mode PTY"
  done
fi
