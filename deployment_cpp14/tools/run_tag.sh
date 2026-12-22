#!/usr/bin/env bash
# One route and one mode per invocation. "check" cannot open the serial port.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ $# == 2 ]] || { echo 'Usage: bash tools/run_tag.sh A|B|C|D check|fixed|actor_adapt|critic_adapt|full_adapt' >&2; exit 2; }
case "$1" in
    A) name=A_figure_eight ;;
    B) name=B_hairpin_slalom ;;
    C) name=C_open_racing ;;
    D) name=D_spiral_slalom ;;
    *) echo 'Expected A, B, C or D' >&2; exit 2 ;;
esac
: "${TAG_CAMERA_IP:?Set TAG_CAMERA_IP to the IPv4 address of the camera computer}"
case "${TAG_FRAME:-csv}" in
    csv) settings=config/tag_start.settings ;;
    csv_480x240) settings=config/tag_start_480x240.settings ;;
    *) echo 'Expected TAG_FRAME=csv or csv_480x240' >&2; exit 2 ;;
esac
export TAG_START_SETTINGS="$settings" START_POSE=tag STATE_ESTIMATOR="${STATE_ESTIMATOR:-cg}"
if [[ "$2" == check ]]; then
    exec build/tag_start_check "$TAG_CAMERA_IP" "$settings" \
        "examples/compact_refs_420x240_footprint_extended/references/$name.csv"
fi
if [[ "$1" == A ]]; then
    exec bash tools/run_figure_eight.sh "$2"
fi
exec bash tools/run_compact_route.sh "$1" "$2"
