#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# != 5 ]]; then
    echo "Usage: bash tools/run_pose.sh A|B|C|D check|fixed|actor_adapt|critic_adapt|full_adapt X_m Y_m yaw_deg" >&2
    exit 2
fi
exec python3 tools/start.py --camera "$@"
