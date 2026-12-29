#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
route=${1:-A}
mode=${2:-fixed}
case "$route" in A|B|D) ref=$route;; C) ref=C-extended;; *) echo "Expected A B C D"; exit 2;; esac
case "$mode" in fixed|actor_adapt|critic_adapt|full_adapt) ;; *) echo "Unknown mode"; exit 2;; esac
if ! sha256sum -c build/hse2_pty.sha256; then
  echo "Run bash tools/check_hse2.sh --pty successfully first"; exit 2
fi
unset NMPC_V112_SHADOW NMPC_V113_SHADOW NMPC_HSE2 START_POSE NMPC_V111_BIAS NMPC_V114E NMPC_V113_YAW_TEST HARDWARE_RUNNER REPLAY_GROUND
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NMPC_PROFILE=V11 STATE_ESTIMATOR=ekf
export NMPC_V111_SCALE=1.014
if (( $# <= 2 )); then
  read -r -p "Camera X_m Y_m yaw_deg: " x y yaw
elif (( $# == 5 )); then
  x=$3 y=$4 yaw=$5
else
  echo "Usage: bash tools/run_hse2.sh A fixed [X Y yaw]"; exit 2
fi
out="hardware_runs/V11_capture_${route}_${mode}_$(date +%Y%m%d_%H%M%S)"
model="models/V11_${mode}.model"
test ! -e "$out"
echo "V11 only. HSE2 replay after exit. Record AprilTag separately. Check HSE firmware."
echo "Run ID: $out"
start=$(date -u +%FT%TZ)
rc=0
bash tools/run_open_racing.sh "$mode" "$model" "$out" vx030 "$ref" "$x" "$y" "$yaw" || rc=$?
if [[ -d "$out" ]]; then
  {
    echo "launcher_utc=$start"
    echo "firmware_expected=V11.4B2_HSE_unverified"
    echo "route=$route mode=$mode"
    git rev-parse HEAD || echo unknown
    sha256sum build/hardware_runner "$model"
  } > "$out/hse2_manifest.txt"
  audit=0
  python3 tools/hse2_timing.py "$out" || audit=$?
  python3 tools/single_hse2.py "$out" || audit=$?
  tar -czf "$out.tar.gz" "$out"
  echo "Archive $out.tar.gz"
  if (( rc == 0 )); then rc=$audit; fi
fi
exit "$rc"
