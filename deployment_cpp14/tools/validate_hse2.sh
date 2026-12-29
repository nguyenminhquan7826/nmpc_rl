#!/usr/bin/env bash
# Offline only. Run after check_hse2.sh. Never opens a serial port.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cmake --build build --target hse2_closed_loop -j2
mkdir -p offline_validation
out=$(mktemp -d offline_validation/hse2_closed_XXXXXXXX)
echo "Results $out/results.csv"
echo 'route,scenario,mode,status,steps,progress_m,tracking_rmse_mm,peak_cte_mm,localization_rmse_mm,last_true_cte_mm,last_est_cte_mm,est_progress_m' > "$out/results.csv"
rc=0
for scenario in clean noise; do
  for path in examples/compact_refs_420x240_footprint_extended/references/[ABCD]_*.csv; do
    build/hse2_closed_loop "$path" "$scenario" | tee -a "$out/results.csv" || rc=1
  done
done
[[ $(wc -l < "$out/results.csv") -eq 33 ]] || rc=1
exit "$rc"
