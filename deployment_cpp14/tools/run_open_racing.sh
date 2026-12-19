#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")/.."

CHECK_ONLY=0
if [[ "${1:-}" == "--check" ]]; then
    CHECK_ONLY=1
    shift
fi
if [[ "${1:-}" == "--help" || $# -gt 4 ]]; then
    echo "Usage: $0 [--check] [mode] [model-path|PA2-B] [output] [vx024|vx030]"
    echo "Default: PA2-B, vx030; --check never opens UART or starts the controller."
    [[ $# -le 4 ]] && exit 0
    exit 1
fi

MODE="${1:-fixed}"
MODEL_ARG="${2:-PA2-B}"
OFFICIAL=0
if [[ "$MODEL_ARG" == "PA2-B" ]]; then
    OFFICIAL=1
    case "$MODE" in
        fixed) MODEL=models/T02.model ;;
        actor_adapt) MODEL=models/PA2_T02_actor.model ;;
        critic_adapt) MODEL=models/PA2B_T02_critic.model ;;
        full_adapt) MODEL=models/PA2B_T02_full.model ;;
        *) echo "Unsupported mode: $MODE"; exit 1 ;;
    esac
    PROFILE="${4:-vx030}"
    [[ "$PROFILE" == "vx030" ]] || { echo "Official PA2-B requires the validated vx030 profile."; exit 1; }
    OUT="${3:-hardware_runs/PA2B_vx030_${MODE}_$(date +%Y%m%d_%H%M%S)}"
else
    # Historical explicit model-path calls preserve their old default profile.
    MODEL="$MODEL_ARG"
    PROFILE="${4:-vx024}"
    OUT="${3:-hardware_runs/open_racing_${MODE}_$(date +%Y%m%d_%H%M%S)}"
fi
REFERENCE=offline_validation/compact_v20_v010_20261205_141838/references/C_open_racing_v020.csv
SETTINGS=hardware_inputs_v20_timing/hardware_sign_corrected.settings

ADAPTIVE=()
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
test ! -e "$OUT.tar.gz"
test -f "$REFERENCE"
test -f "$SETTINGS"

# Verify the plotting environment before permitting a physical run.
PLOT_PYTHON="${PLOT_PYTHON:-python3}"
if ! "$PLOT_PYTHON" -c 'import matplotlib, numpy'; then
    echo "Install matplotlib and numpy in the active Python environment before running."
    exit 1
fi

if [[ "$OFFICIAL" == 1 ]]; then
    # Audit source checkpoint, all model bytes and the exact validated route/settings.
    "$PLOT_PYTHON" - "$MODE" "$MODEL" "$REFERENCE" "$SETTINGS" <<'PY'
import csv
import sys
from pathlib import Path
sys.path.insert(0, "tools")
from verify_train_transfer import verify, blob_sha, require

mode, model, reference, settings = sys.argv[1:]
manifest = verify(protocol="PA2-B")
entry = manifest["models"][mode]
require(Path(model) == Path("models") / entry["model"], "Unexpected official model path")
for file, sha in ((reference, "e072b714e2469cf06d19fe92b84497d9f105b5c1"),
                  (settings, "802ce9b113725c3f66b4f5b207bacaf817ab0a04")):
    require(blob_sha(Path(file), sha, text=True) == sha, "Validated input changed: " + file)
with open(reference, newline="") as stream:
    rows = list(csv.DictReader(stream))
require(len(rows) == 1444 and abs(float(rows[-1]["s_m"]) - 14.4264934282) < 1e-9,
        "Not the complete validated Open Racing map")
print("Official PA2-B full-map inputs: PASS (1444 points; 14.4264934282 m)")
PY
fi

echo "======================================"
echo "Protocol: $(if [[ "$OFFICIAL" == 1 ]]; then echo PA2-B; else echo explicit-model; fi)"
echo "Controller: $MODE"
echo "Model: $MODEL"
echo "Output: $OUT"
echo "Reference speed: 0.2 m/s"
echo "NMPC constraints: x2"
echo "Prediction vx upper: $VX_UPPER m/s"
echo "Measured window guard: 0.24 m/s; raw guard: 0.25 m/s"
echo "Velocity estimator: Stage36"
echo "======================================"

if [[ "$CHECK_ONLY" == 1 ]]; then
    echo "CHECK ONLY: no UART, no ARM, no hardware runner invocation."
    exit 0
fi

echo "Check steering, transmission, servo power,"
echo "clear test area and independent emergency cutoff."
read -r -p "Physical preflight completed? Type YES: " READY
[[ "$READY" == "YES" ]] || exit 1

RC=0
./build/hardware_runner \
 --model "$MODEL" \
 --settings "$SETTINGS" \
 --reference "$REFERENCE" \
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
