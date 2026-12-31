#!/usr/bin/env bash
# Experimental physical ground run, explicit opt-in. One run per invocation.
set -euo pipefail
cd "$(dirname "$0")/.."
unset NMPC_HSE2_CTE_X2 NMPC_HSE2_GEOMETRY
stamp=build/hse2_hardware_pty.sha256
prefix=V1154_HSE2
geometry=0
if [[ ${1:-} == --geometry ]]; then
    shift
    [[ ${1:-} == A && -n ${2:-} ]] || { echo "Geometry trial requires A and an explicit mode"; exit 2; }
    geometry=1
fi
if [[ ${1:-} == --cte-x2 ]]; then
    shift
    [[ ${1:-} == A && -n ${2:-} ]] || { echo "Trial requires A and an explicit mode"; exit 2; }
    stamp="build/hse2_x2_${2}_pty.sha256"
    prefix=V1154_CTE10_HSE2
    export NMPC_HSE2_CTE_X2=1
    echo "A $2 trial: 10 cm tracking corridor. Check extra clearance and emergency cutoff."
fi
route=${1:-A}
mode=${2:-fixed}
case "$route" in A|B|D) ref=$route;; C) ref=C-extended;; *) echo "Expected A B C D"; exit 2;; esac
case "$mode" in fixed|actor_adapt|critic_adapt|full_adapt) ;; *) echo "Unknown mode"; exit 2;; esac
if [[ "$route" == A ]]; then
    if [[ -z ${NMPC_HSE2_CTE_X2:-} ]]; then
        stamp="build/hse2_1155a_${mode}_pty.sha256"
        prefix=V1155A_HSE2
    else
        prefix=V1155A_CTE10_HSE2
    fi
    echo "V1155A A only: static steering LUT, RUN center 72, STOP/ARM 75. Check linkage before enabling drive."
else
    echo "Legacy steering on routes B-D"
fi
if (( geometry )); then
    stamp="build/hse2_geometry_${mode}_pty.sha256"
    prefix=V1155D_HSE2
    export NMPC_HSE2_GEOMETRY=1
    echo "Experimental V1155C XY/travel calibration, standard safety limits. Input raw tag centre."
fi
source tools/hse2_manifest.sh
hse2_verified "$stamp" || { echo "Run bash tools/check_hse2.sh --pty-geometry $mode for geometry, --pty-x2 for CTE trial or --pty for standard runs"; exit 2; }
python3 tools/restore_v11.py --check
unset NMPC_V112_SHADOW NMPC_V113_SHADOW NMPC_V111_SCALE NMPC_V111_BIAS NMPC_V114E NMPC_V113_YAW_TEST START_POSE HARDWARE_RUNNER REPLAY_GROUND NMPC_HSE2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NMPC_PROFILE=V11 STATE_ESTIMATOR=cg
if (( $# == 2 )); then
    read -r -p "Camera X_m Y_m yaw_deg: " x y yaw
elif (( $# == 5 )); then
    x=$3 y=$4 yaw=$5
else
    echo "Usage: bash tools/run_hse2_hardware.sh A fixed [X Y yaw]"; exit 2
fi
echo "Confirm V11.4B2 HSE is flashed and reset. Stop all other serial readers."
echo "HSE2 controls the real car; record AprilTag independently. Existing limits remain enabled."
read -r -p "HSE firmware confirmed and vehicle stationary? Type HSE: " confirmed
[[ "$confirmed" == HSE ]] || exit 2
hse2_verified "$stamp" || { echo "Inputs changed during confirmation"; exit 2; }
export NMPC_HSE2=hardware
mkdir -p hardware_runs
out="hardware_runs/${prefix}_${route}_${mode}_$(date +%Y%m%d_%H%M%S)"
model="models/V11_${mode}.model"
test ! -e "$out"
echo "Run ID: $out"
start=$(date -u +%FT%TZ)
rc=0
bash tools/run_open_racing.sh "$mode" "$model" "$out" vx030 "$ref" "$x" "$y" "$yaw" || rc=$?
if [[ -d "$out" ]]; then
    {
        echo "launcher_utc=$start"
        echo "firmware_expected=V11.4B2_HSE_operator_confirmed"
        echo "route=$route mode=$mode"
        git rev-parse HEAD || echo unknown
        sha256sum build/hardware_runner "$model"
    } > "$out/hse2_manifest.txt"
    audit=0
    python3 tools/hse2_timing.py "$out" || audit=$?
    python3 tools/audit_hse2.py --hardware "$out" || audit=$?
    tar -czf "$out.tar.gz" "$out"
    echo "Archive: $out.tar.gz"
    if (( rc == 0 )); then rc=$audit; fi
fi
exit "$rc"
