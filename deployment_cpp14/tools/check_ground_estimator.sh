#!/usr/bin/env bash
# PTY only. No /dev/ttyACM0, physical preflight or real motor commands.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export STATE_ESTIMATOR="${1:-cg}"
export COMPACT_ROUTE="${2:-A}"
case "$STATE_ESTIMATOR" in
    legacy|cg|ekf|ekf-imu) ;;
    *) echo 'Expected legacy, cg, ekf or ekf-imu' >&2; exit 2 ;;
esac
case "$COMPACT_ROUTE" in
    A) target=TrackingPTY.test_figure_eight_four_modes ;;
    B|C|D) target=TrackingPTY.test_compact_route_four_modes ;;
    *) echo 'Expected A, B, C or D' >&2; exit 2 ;;
esac
export HARDWARE_RUNNER="${HARDWARE_RUNNER:-$PWD/build/hardware_runner}"
test -x "$HARDWARE_RUNNER" || { echo "Build hardware_runner first" >&2; exit 1; }
mkdir -p offline_validation
STAGE31_OUT=$(mktemp -d "$PWD/offline_validation/pty_${COMPACT_ROUTE}_${STATE_ESTIMATOR}_XXXXXX")
export STAGE31_OUT
echo "PTY only. Output $STAGE31_OUT"
python3 tests/test_tracking_pty.py "$target" -v
