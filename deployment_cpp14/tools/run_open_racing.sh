#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

MODE="${1:-fixed}"
MODEL="${2:-hardware_inputs_stage34/Original_V20.model}"
OUT="${3:-hardware_runs/open_racing_${MODE}_$(date +%Y%m%d_%H%M%S)}"

ROUTE="${5:-C}"
ROUTE_FLAGS=()
case "$ROUTE" in
    C)
        REF=offline_validation/compact_v20_v010_20261205_141838/references/C_open_racing_v020.csv
        X0=0.7396091873 Y0=3.5855424777 YAW0=-1.024360835 DURATION=130 ;;
    A)
        REF=examples/compact_refs_420x240_footprint_extended/references/A_figure_eight.csv
        X0=2.3464131852 Y0=1.0599982836 YAW0=133.78564516304723 DURATION=80
        ROUTE_FLAGS+=(--ground-figure-eight) ;;
    B|C-extended|D)
        case "$ROUTE" in
            B) ID=B; NAME=B_hairpin_slalom; X0=.7161508148 Y0=.3553217923 YAW0=7.009451074071466 ;;
            C-extended) ID=C; NAME=C_open_racing; X0=.4781067153 Y0=2.0262208459 YAW0=-23.757179313063967 ;;
            D) ID=D; NAME=D_spiral_slalom; X0=1.8858088578 Y0=.6511727672 YAW0=69.58497937350482 ;;
        esac
        REF="examples/compact_refs_420x240_footprint_extended/references/$NAME.csv"
        DURATION=100
        ROUTE_FLAGS+=(--ground-compact-route "$ID") ;;
    *) echo "Supported routes: A, B, C (legacy), C-extended, D"; exit 1 ;;
esac

# A-D launchers optionally forward a measured AprilTag pose after the route.
pose_csv=
if (( $# > 5 )); then
    if (( $# != 8 )) || [[ "$ROUTE" == C || "$MODE" == all || "${START_POSE:-}" == tag ]]; then
        echo "Expected one A-D run and camera X_m Y_m yaw_deg without UDP tag mode" >&2
        exit 2
    fi
    STATE_ESTIMATOR="${STATE_ESTIMATOR:-ekf}"
    [[ "$STATE_ESTIMATOR" != legacy ]] || { echo "Measured start requires cg or ekf" >&2; exit 2; }
    pose_csv=$(python3 - "$X0" "$Y0" "$YAW0" "$6" "$7" "$8" <<'PY'
import math, os, sys
try:
    rx, ry, ra, x, y, a = map(float, sys.argv[1:])
except ValueError:
    sys.exit("Expected camera X and Y in metres, yaw in degrees")
if not all(map(math.isfinite, (x,y,a))) or abs(a)>360:
    sys.exit("Invalid camera pose")
# Camera frame used for the 24 December trials.
px, py = x - .30, y
dx, dy, da = 100*(rx-px), 100*(ry-py), (ra-a+180)%360-180
if math.hypot(dx,dy)>3 or abs(da)>3:
    sys.exit(f"Reposition vehicle: ref minus measured {dx:.3f} cm, {dy:.3f} cm, {da:.3f} deg")
if os.getenv("NMPC_HSE2_GEOMETRY") == "1":
    # Keep original raw-tag preflight; also validate the corrected CG start.
    cgx, cgy = px+.01*math.cos(math.radians(a)), py+.01*math.sin(math.radians(a))
    if math.hypot(rx-cgx,ry-cgy)>.03:
        sys.exit("Reposition vehicle: geometry-corrected CG start exceeds 3 cm")
print(x,y,a,px,py,ra-da,dx,dy,da,sep=",")
PY
    )
    IFS=, read -r cx cy ca px py pa START_DX_CM START_DY_CM START_DYAW_DEG <<< "$pose_csv"
    START_POSE=manual
    echo "Camera (m,deg) $cx $cy $ca -> route $px $py $pa"
    echo "Reference minus measured (cm,deg) $START_DX_CM $START_DY_CM $START_DYAW_DEG"
fi
STATE_ESTIMATOR="${STATE_ESTIMATOR:-legacy}"
case "$STATE_ESTIMATOR" in
    legacy) ;;
    cg|ekf|ekf-imu)
        [[ "$ROUTE" != C && "${4:-}" == vx030 ]] || { echo "Requires compact A-D vx030"; exit 1; }
        ROUTE_FLAGS+=(--ground-estimator "$STATE_ESTIMATOR") ;;
    *) echo "Expected legacy, cg, ekf or ekf-imu"; exit 1 ;;
esac
if [[ "${START_POSE:-reference}" == tag ]]; then
    : "${TAG_CAMERA_IP:?Set TAG_CAMERA_IP to the IPv4 address of the camera computer}"
    : "${TAG_START_SETTINGS:?Missing tag settings file}"
    test -f "$TAG_START_SETTINGS"
    [[ "$ROUTE" != C && "$STATE_ESTIMATOR" != legacy && "${4:-}" == vx030 ]] || exit 2
    ROUTE_FLAGS+=(--tag-start "$TAG_CAMERA_IP" "$TAG_START_SETTINGS")
elif [[ "${START_POSE:-reference}" == manual ]]; then
    ROUTE_FLAGS+=(--manual-start "${START_DX_CM:?}" "${START_DY_CM:?}" "${START_DYAW_DEG:?}")
elif [[ "${START_POSE:-reference}" != reference ]]; then
    echo "Expected START_POSE=reference, manual or tag" >&2; exit 2
fi
ADAPTIVE=()
PROFILE="${4:-vx024}"
PREDICTION=()
case "$PROFILE" in
    vx024) VX_UPPER=0.24 ;;
    vx030) VX_UPPER=0.30; PREDICTION+=(--ground-vx-upper030) ;;
    *) echo "Supported prediction profiles: vx024, vx030"; exit 1 ;;
esac

if [[ "$MODE" == all ]]; then
    test ! -e "$OUT"
    mkdir -p "$OUT"
    for trial_mode in fixed actor_adapt critic_adapt full_adapt; do
        echo
        echo "Place the stopped vehicle at the Open Racing start for $trial_mode."
        bash "$SCRIPT_DIR/run_open_racing.sh" "$trial_mode" "$MODEL" "$OUT/$trial_mode" "$PROFILE" "$ROUTE"
        summary="$OUT/$trial_mode/summary.txt"
        for expected in reason=completed route_goal_reached=1 tracking_missed_slots=0 stop_ack=1 stationary_confirmed=1; do
            if ! grep -Fxq "$expected" "$summary"; then
                echo "Stopping after $trial_mode. Missing $expected in $summary." >&2
                exit 1
            fi
        done
    done
    echo "Four-mode results: $OUT"
    exit 0
fi

case "$MODE" in
    fixed)
        ;;
    actor_adapt|critic_adapt|full_adapt)
        ADAPTIVE+=(--confirm-adaptive-ground)
        ;;
    *)
        echo "Supported modes: fixed, actor_adapt, critic_adapt, full_adapt, all"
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
echo "Controller: $MODE | Route: $ROUTE"
echo "Model: $MODEL"
echo "Output: $OUT"
echo "Reference start (m, deg): X=$X0 Y=$Y0 yaw=$YAW0"
if [[ "${START_POSE:-reference}" == tag ]]; then
    echo "Initial pose from AprilTag | $TAG_CAMERA_IP | $TAG_START_SETTINGS"
fi
echo "Reference speed: 0.2 m/s"
echo "NMPC constraints: x2"
echo "Prediction vx upper: $VX_UPPER m/s"
echo "Measured window guard: 0.24 m/s; raw guard: 0.25 m/s"
HSE2_FLAGS=()
if [[ "${NMPC_HSE2:-}" == hardware ]]; then
    [[ "$STATE_ESTIMATOR" == cg && "${START_POSE:-}" == manual ]] || exit 2
    HSE2_FLAGS+=(--confirm-hse2-hardware)
    echo "State estimator: HSE2 | Stage36 and CG are independent safety checks"
else
    echo "Velocity estimator: Stage36 | State estimator: $STATE_ESTIMATOR"
fi
if [[ "$STATE_ESTIMATOR" == ekf-imu ]]; then
    echo "Requires gravity-free m/s² in body axes (+X forward, +Y left), IMU 10 cm back/right."
    read -r -p "Verified these acceleration axes and units? Type YES: " VERIFIED
    [[ "$VERIFIED" == YES ]] || exit 1
    ROUTE_FLAGS+=(--confirm-body-accel)
fi
echo "======================================"

echo "Check steering, transmission, servo power,"
echo "clear test area and independent emergency cutoff."
read -r -p "Physical preflight completed? Type YES: " READY
[[ "$READY" == "YES" ]] || exit 1

RC=0
./build/hardware_runner \
 --model "$MODEL" \
 --settings hardware_inputs_v20_timing/hardware_sign_corrected.settings \
 --reference "$REF" \
 --output "$OUT" \
 --device /dev/ttyACM0 \
 --mode "$MODE" \
 --seed 0 \
 --x0 "$X0" \
 --y0 "$Y0" \
 --yaw0-deg "$YAW0" \
 --tracking-ground-test \
 --confirm-clear-ground-cutoff-ready \
 --confirm-speed020-preflight \
 "${ADAPTIVE[@]}" \
 "${HSE2_FLAGS[@]}" \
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
 "${ROUTE_FLAGS[@]}" \
 --duration "$DURATION" || RC=$?

# The runner has exited; never render plots in the NMPC control loop.
# Retain partial logs/plots even when the run stopped on a guard.
PLOT_RC=0
if [ -d "$OUT" ]; then
    if [[ -n "$pose_csv" ]]; then
        printf '%s\n' 'route,mode,camera_x_m,camera_y_m,camera_yaw_deg,x0_m,y0_m,yaw0_deg,ref_minus_x_cm,ref_minus_y_cm,ref_minus_yaw_deg' \
            "${ROUTE%-extended},$MODE,$pose_csv" > "$OUT/initial_pose.csv"
    fi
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

