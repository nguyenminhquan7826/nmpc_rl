# HSE3 – V11.5.8 offline cross-route audit (2027-01-02)

This package extends V11.5.6 HSE3. **No hardware approval or control code is changed.**
Default HSE3 calibration is unchanged. The native replay now accepts an explicit
diagnostic steering mapping (`legacy` or `V1155A`); tests establish that the
mapping does not influence position or velocity. The implementation remains
onboard-only. AprilTag is used for offline calibration/validation, never feedback.

## Reproduce

Unzip into the deployment_cpp14 folder containing the original HSE3, deployed
source, and tools/geometry_v1155c.py. Building this package does not build or run
the hardware runner. Python requires numpy, pandas, scipy, matplotlib.

```bash
bash hse3/build.sh
mkdir -p bcd_data
tar -xzf /path/to/BCD_4modes_geometry.tar.gz -C bcd_data
# Extract April_tag.rar separately, flatten CSV files to bcd_tags.
OPENBLAS_NUM_THREADS=1 python3 hse3/validate_bcd.py \
  --pi bcd_data/hardware_runs --tag bcd_tags --a-data . \
  --out hse3/results_bcd_new
python3 hse3/report_bcd.py hse3/results_bcd_new
```

The `--a-data` argument points to the data root arranged as described in the
original hse3/README.md (12 historical A pairs). Omit it to perform BCD-only
validation, but the four-route gate/plot will then refuse the incomplete input.
No need to run the vehicle. Source data are not bundled. Native replay can
also use explicit numerical coefficients; none of the fitted sets is a
hardware-approved profile.

## Evidence

15 BCD Pi runs, 7 completed and 8 failed; 12 historical A runs. The BCD runs
have geometry off and legacy steering recorded. 15 distinct camera segments
were matched across 13 unique files by route, time/duration and trajectory
similarity. Two long CSVs include multiple runs. Pairing is inferred rather
than hardware-trigger synchronized. Fine alignment uses yaw increments over
bounded time shifts independent of candidate parameters; no spatial fit,
no per-run rotation/translation, no interpolation through camera gaps in
local calibration. BCD: 5944 camera pairs, 88.9–99.9% temporal span coverage
(the second B fixed capture begins late), maximum adjacent valid frame
spacing approximately 0.130 s. A: 8582 pairs, larger camera gaps.
Camera position is converted to CG by subtracting 0.30 m map X and adding
0.010 m along body yaw (tag at 0.100 m, modeled CG at 0.110 m forward of rear
axle). CG is an assumption, not independently measured mass center.
The logged HSE2 comparator is the actual logged point, without retrospective
geometry shift; the geometry comparator and HSE3 use the corrected CG convention.
Hence the logged comparator is contextual, not the primary apples-to-apples baseline.

RMSE is the mean of per-run 2D position RMSE against AprilTag. End is RMSE on
the final 20% of *recorded progress*, including runs that aborted. It is not
endpoint error or CTE. Device timestamp alignment and camera errors remain.
All 27 native replays passed sequence/time checks, finite output, internal and
mapped positive-definite covariance tests, and NIS arithmetic; 0 rejected rows.
All 15 BCD runs have rest data, gyro mean bias range -0.01885 to +0.02209 deg/s,
mean per-run SD 0.09258 deg/s; counts constant. Quiet data do not establish
dynamic measurement noise or Gaussian independence.

## Results (cm, mean per-run RMSE)
| Route | Logged | Geometry HSE2 | HSE3 original | LORO position+yaw |
|---|---:|---:|---:|---:|
| A | 5.210 | 3.121 | 2.910 | 3.982 |
| B | 4.903 | 6.338 | 6.961 | 4.138 |
| C | 4.150 | 3.602 | 4.485 | 3.078 |
| D | 5.805 | 3.621 | 3.768 | 3.235 |

BCD mean: HSE3 original 5.119 cm, geometry HSE2 4.519 cm; LORO
position+yaw 3.473 cm, a 32.2% decrease against original HSE3. A degrades 36.8%.
End metric BCD 6.105 -> 4.144 cm. Yaw BCD 1.103 -> 1.004 deg.
All 27 runs equal weight: 4.137 -> 3.699 cm. Different folds use different
coefficients (leave one entire route out), not a single deployable model.
Selection among variants on these same folds is exploratory, not new blind
validation. The unsigned bend parameter reached the bound in three of four
position+yaw folds. No candidate meets the pre-existing target on every
route (XY <=2 cm, yaw <=0.7 deg, end <=3 cm and no regression).
The all-run simple candidate is separately marked in-sample and not approved.

## Diagnostic findings
- B Actor yaw error (HSE3 original) starts -0.069 deg and ends +8.143 deg
  (mean first/last second); XY last-second mean 17.526 cm. It also exists in
  the raw heading and gyro-only integration. It is not merely startup yaw.
  Neither gyro-only nor a blanket yaw scale fixes this. Camera yaw biases
  remain possible; use repeated bidirectional tests.
- BCD 14 sufficiently long runs, fixed lag 180 ms identified on earlier A
  data: median per-run yaw-rate residual 2.360 deg/s with legacy mapping,
  1.568 deg/s with V1155A LUT. This is a command-to-yaw model diagnostic on
  the same actual commands, not evidence of improved closed-loop trajectory.
  Short C critic excluded from steering calculation, not from localization
  evaluation.
- NIS median of per-run means: gyro 0.545, heading 0.139, encoder 0.0147.
  Correlated/windowed measurements and low excitation preclude treating
  these as proof of correct Q/R. Do not shrink R based on NIS alone.
- Candidate position+yaw parameter estimates across held-out routes vary:
  scale 0.962886–0.970277, turn -0.021257 to -0.016131 m,
  bend -0.025 to -0.016788 m, heading 1.008539–1.010590.
  Encoder scale and unsigned bend compensation are poorly separated.
  This is why new data on straight and equal-radius bidirectional curves
  are needed before freezing a candidate.

## Results files
metrics.csv / zones.csv: run and zone results
alignment.csv / timing_sensitivity.csv: camera alignment and ±40/80 ms sensitivity
fold_parameters.csv / local_parameters.csv: calibration and entire-route holdout
stationary.csv / nis.csv / drift.csv / yaw_sources.csv: sensor evidence
steering.csv: actual legacy and diagnostic LUT with fixed/optimized lag
offline_gate.csv: offline target checks only
cross_route_rmse.png: summary figure

## Next real-data check (not included as live code)
Obtain stationary logs before and after warmup, repeat straight forward
distance with same speed, then equal-radius left/right runs, repeat B Actor
and a matched baseline with the verified steering configuration. Record
camera independently, preserve all guards and controller weights. Freeze
a candidate before assessing another A–D campaign. Do not force mode
ranking or use camera to correct online. No PTY/live HSE3 approval in this release.
