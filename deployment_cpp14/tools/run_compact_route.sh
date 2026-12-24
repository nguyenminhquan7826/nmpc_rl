#!/usr/bin/env bash
set -euo pipefail

route="${1:-}"
case "$route" in
    B|D) runner_route="$route" ;;
    C) runner_route=C-extended ;;
    *) echo "Usage: bash tools/run_compact_route.sh B|C|D [mode] [camera_X_m camera_Y_m yaw_deg]" >&2; exit 2 ;;
esac
mode="${2:-fixed}"
case "$mode" in
    fixed) model=T02 ;;
    actor_adapt) model=T02_train_actor ;;
    critic_adapt) model=T02_train_critic ;;
    full_adapt) model=T02_train_full ;;
    *) echo "Usage: bash tools/run_compact_route.sh B|C|D [fixed|actor_adapt|critic_adapt|full_adapt] [camera_X_m camera_Y_m yaw_deg]" >&2; exit 2 ;;
esac
case "${NMPC_PROFILE:-V11}" in
    V11|V11_LR50) model="${NMPC_PROFILE:-V11}_${mode}" ;;
    T02) ;; # Original deployment
    *) echo "Expected NMPC_PROFILE=V11, V11_LR50 or T02" >&2; exit 2 ;;
esac
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$script_dir/run_open_racing.sh" "$mode" "models/$model.model" \
    "hardware_runs/compact_${route}_${mode}_$(date +%Y%m%d_%H%M%S)" vx030 "$runner_route" "${@:3}"
