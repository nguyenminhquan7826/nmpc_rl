#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")/.."

MODE="${1:-fixed}"
MODEL="${2:-hardware_inputs_stage34/Original_V20.model}"
OUT="${3:-hardware_runs/open_racing_${MODE}_$(date +%Y%m%d_%H%M%S)}"

ADAPTIVE=()

case "$MODE" in
    fixed)
        ;;
    full_adapt)
        ADAPTIVE+=(--confirm-adaptive-ground)
        ;;
    *)
        echo "Supported modes: fixed, full_adapt"
        exit 1
        ;;
esac

test -x build/hardware_runner
test -f "$MODEL"
test ! -e "$OUT"

echo "======================================"
echo "Controller: $MODE"
echo "Model: $MODEL"
echo "Output: $OUT"
echo "Reference speed: 0.2 m/s"
echo "NMPC constraints: x2"
echo "Velocity estimator: Stage36"
echo "======================================"

echo "Check steering, transmission, servo power,"
echo "clear test area and independent emergency cutoff."
read -r -p "Physical preflight completed? Type YES: " READY
[[ "$READY" == "YES" ]] || exit 1

./build/hardware_runner \
 --model "$MODEL" \
 --settings hardware_inputs_v20_timing/hardware_sign_corrected.settings \
 --reference offline_validation/compact_v20_v010_20261205_141838/references/C_open_racing_v020.csv \
 --output "$OUT" \
 --device /dev/ttyACM0 \
 --mode "$MODE" \
 --seed 0 \
 --x0 0.7396091873 \
 --y0 3.5855424777 \
 --yaw0-deg -1.024360835 \
 --tracking-ground-test \
 --confirm-clear-ground-cutoff-ready \
 --confirm-speed020-preflight \
 "${ADAPTIVE[@]}" \
 --bench-velocity80 \
 --bench-steering \
 --ground-open-racing \
 --ground-steering-20deg \
 --ground-arc-yaw015 \
 --ground-servo25 \
 --ground-servo30-yaw2x \
 --ground-vmin025 \
 --ground-vref020 \
 --duration 130 || {
    RC=$?
    echo "Run stopped with exit code: $RC"
    if [ -f "$OUT/summary.txt" ]; then
        cat "$OUT/summary.txt"
        tar -czf "$OUT.tar.gz" "$OUT"
    fi
    exit "$RC"
}

cat "$OUT/summary.txt"

tar -czf "$OUT.tar.gz" "$OUT"

echo "Archive: $OUT.tar.gz"
