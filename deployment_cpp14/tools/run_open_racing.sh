#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")/.."

MODE="${1:-fixed}"
MODEL="${2:-hardware_inputs_stage34/Original_V20.model}"
OUT="${3:-hardware_runs/open_racing_${MODE}_$(date +%Y%m%d_%H%M%S)}"

ADAPTIVE=()
PROFILE="${4:-vx024}"
PREDICTION=()
case "$PROFILE" in
    vx024) VX_UPPER=0.24 ;;
    vx030) VX_UPPER=0.30; PREDICTION+=(--ground-vx-upper030) ;;
    *) echo "Supported prediction profiles: vx024, vx030"; exit 1 ;;
esac

case "$MODE" in
    fixed)
        ;;
    actor_adapt|critic_adapt|full_adapt)
        ADAPTIVE+=(--confirm-adaptive-ground)
        ;;
    *)
        echo "Supported modes: fixed, actor_adapt, critic_adapt, full_adapt"
        exit 1
        ;;
esac

test -x build/hardware_runner
test -f "$MODEL"
test ! -e "$OUT"

# Verify the plotting environment before permitting a physical run.
PLOT_PYTHON="${PLOT_PYTHON:-python3}"
if ! "$PLOT_PYTHON" -c 'import matplotlib, numpy'; then
    echo "Install matplotlib and numpy in the active Python environment before running."
    exit 1
fi

echo "======================================"
echo "Controller: $MODE"
echo "Model: $MODEL"
echo "Output: $OUT"
echo "Reference speed: 0.2 m/s"
echo "NMPC constraints: x2"
echo "Prediction vx upper: $VX_UPPER m/s"
echo "Measured window guard: 0.24 m/s; raw guard: 0.25 m/s"
echo "Velocity estimator: Stage36"
echo "======================================"

echo "Check steering, transmission, servo power,"
echo "clear test area and independent emergency cutoff."
read -r -p "Physical preflight completed? Type YES: " READY
[[ "$READY" == "YES" ]] || exit 1

RC=0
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
 "${PREDICTION[@]}" \
 --bench-velocity80 \
 --bench-steering \
 --ground-open-racing \
 --ground-steering-20deg \
 --ground-arc-yaw015 \
 --ground-servo25 \
 --ground-servo30-yaw2x \
 --ground-vmin025 \
 --ground-vref020 \
 --duration 130 || RC=$?

# The runner has exited; never render plots in the NMPC control loop.
# Retain partial logs/plots even when the run stopped on a guard.
PLOT_RC=0
if [ -d "$OUT" ]; then
    if [ -f "$OUT/summary.txt" ]; then
        cat "$OUT/summary.txt"
    fi
    "$PLOT_PYTHON" tools/plot_learning_diagnostics.py "$OUT" || PLOT_RC=$?
    tar -czf "$OUT.tar.gz" "$OUT"
    echo "Archive: $OUT.tar.gz"
fi

if [ "$RC" -ne 0 ]; then
    echo "Controller stopped with exit code: $RC"
    exit "$RC"
fi
if [ "$PLOT_RC" -ne 0 ]; then
    echo "Controller completed; plot export failed (raw logs archived)."
    exit "$PLOT_RC"
fi
