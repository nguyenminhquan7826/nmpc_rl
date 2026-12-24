#!/usr/bin/env bash
set -euo pipefail

mode="${1:-fixed}"
case "$mode" in
    fixed) model=T02 ;;
    actor_adapt) model=T02_train_actor ;;
    critic_adapt) model=T02_train_critic ;;
    full_adapt) model=T02_train_full ;;
    *) echo "Usage: bash tools/run_figure_eight.sh [fixed|actor_adapt|critic_adapt|full_adapt] [camera_X_m camera_Y_m yaw_deg]" >&2; exit 2 ;;
esac
case "${NMPC_PROFILE:-V11}" in
    V11|V11_LR50) model="${NMPC_PROFILE:-V11}_${mode}" ;;
    T02) ;; # Original deployment
    *) echo "Expected NMPC_PROFILE=V11, V11_LR50 or T02" >&2; exit 2 ;;
esac
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$script_dir/run_open_racing.sh" "$mode" "models/$model.model" \
    "hardware_runs/figure_eight_${mode}_$(date +%Y%m%d_%H%M%S)" vx030 A "${@:2}"
