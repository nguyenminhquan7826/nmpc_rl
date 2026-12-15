# Stage32 — hardware-aware RL–NMPC calibration

Offline only. The installer adds a separate `route_controller_calibration` target from the existing C++ route controller; it does not modify `hardware_runner`, firmware, or the original route controller. It aborts on source anchor mismatch. Build on Raspberry Pi with existing CasADi/CMake setup. The native target has NOT yet been built in the assistant environment; Python syntax, candidate models from the actual Stage31C archive, route generation, tape consistency, and critic replay were checked.

## Install/run on Raspberry Pi

From `~/Documents/nmpc_rl/deployment_cpp14`, activate `.venv`, unpack the ZIP (the folder `stage32_calibration` should be under this directory), then:

```bash
python stage32_calibration/install_stage32.py --root "$PWD"
cmake --build build --target route_controller_calibration -j4
```

```bash
RUN=hardware_runs/stage31c_C_open_racing_full_adapt_v020_20261210_210227
OUT=offline_validation/stage32_smoke_$(date +%Y%m%d_%H%M%S)
python stage32_calibration/calibrate_stage32.py --run-dir "$RUN" --output "$OUT" --profile smoke
cat "$OUT/ranking.csv"
```

Smoke = 3 controllers (Fixed, V20, V21) × 2 noise levels (clean/medium) × 1 seed = 6 runs. If original input/binary check fails, inspect the error; do not edit the real hardware settings. If all candidates are ineligible, do not proceed to physical testing. Inspect `runs.csv` and `runs/*/native.log`.

After a successful smoke, screen 15 adaptive configurations + Fixed × 2 noise levels × 2 seeds = 64 trials:

```bash
OUT=offline_validation/stage32_screen_$(date +%Y%m%d_%H%M%S)
python stage32_calibration/calibrate_stage32.py --run-dir "$RUN" --output "$OUT" --profile screen
cat "$OUT/ranking.csv"
```

Select candidate IDs from `ranking.csv` with `eligible=1`; `V21` is an example candidate, not an assumed winner. Validation uses a different generated reference and seeds 101–105, low/medium/high noise. To validate e.g. C5000 and V21:

```bash
OUT=offline_validation/stage32_validate_$(date +%Y%m%d_%H%M%S)
python stage32_calibration/calibrate_stage32.py --run-dir "$RUN" --output "$OUT" --profile validate --candidates C5000 V21
```

For separate ablations, use `--adaptive-mode critic_adapt --candidates C10000 C5000 C2500` or `--adaptive-mode actor_adapt --candidates S075 S050 S025 A025 A010`. V20 and Fixed are automatically included. `--reference` accepts an independent speed-0.2 CAD CSV instead of the generated route, and can be repeated. Do not tune against the final held-out evaluation track. `--noise clean low medium high stress` and `--seeds 0 1 2` can override defaults. `--initial-vx .08` approximates the startup handoff, not the entire startup sequence; `--ey` and `--heading-deg` allow controlled initial errors.

## Method

- Uses archived `initial.model` and `effective_settings.txt` (not `final.model`); verifies V20 values and Stage30C constraints. Candidate models only modify Actor LR, Critic rates, gamma and Gaussian initial sigma head bias. Sigma bounds remain unchanged, so this is initial exploration calibration, not a permanent cap. Fixed Q/R/Qf and initial P remain identical; all runs reset learning state.
- Shared epsilon and measurement tapes by scenario, independent RNG streams. Measurements are perturbed after true RK4 plant propagation. Actor and Critic use measured error/reward. True pose is scored through a separate projection tracker. `vy` estimate is zero as in hardware. Velocity and yaw-rate noise are white Gaussian; X/Y/yaw noise uses stationary AR(1) with rho=.95. The assumed noise standard deviations are NOT sensor-identified. `stress` is a larger hypothetical scenario. Real log raw-vx minus 80ms estimate standard deviation ~0.00706 m/s is only a proxy (different windows and real dynamics), not measurement ground truth.
- Keeps the actual speed-dependent first-command acceleration cap; uses continuous RK4 plant, not physical servo quantization, PID, communication delay, actuator dynamics, encoder/IMU fusion, external position truth or all hardware guards. Initial state, reference tracker, and warm start differ from hardware. Offline compute times are not hardware deadline certification. Failed final solve terminates; no learning from its action. Solver may still retry once, as in the existing native route controller.
- Independent synthetic calibration reference, 8 m, .2 m/s, alternating curvature with straight ends. Validation reference differs. User can supply their own calibration/held-out routes. True-state metrics use samples before each attempted command; final goal checked by simulated true path progress. Screening gates are 50 mm CTE and .15 rad heading on logged true and measured samples; these are post-run criteria, not the complete hardware safety system. Ranking: all scenarios complete, all screening gates pass, matched Fixed runs complete, then mean RMSE ratio to matched Fixed; heading RMSE and steering increment RMS as secondary keys. Review all metrics (especially worst-case and smoothness) before choosing; ranking is not an optimality guarantee. No comparison of discounted return across different gamma; true undiscounted reward is recorded.
- One-factor screening is not full factorial optimization; repeat with selected combinations and independent validation seeds/routes. Hardware noise must be characterized separately with external ground truth/controlled tests. Never deploy candidate `models/*.model` directly before offline validation, explicit hardware preflight and supervised trial.

## Output

`manifest.json`: all inputs and hashes, noise assumptions, seeds and rank rule. `runs.csv`: per trial completion, solver calls, CTE, heading, control increments, true reward, Q/R/P variations and update norms. `ranking.csv`: candidate robustness, paired Fixed ratio and eligibility. `models/`: offline models. `scenarios/`: exact noise and epsilon tapes. `runs/`: native trace, final model, summary and logs. `critic_replay_from_full_adapt.csv`: 30 combinations of Critic LR and gamma replayed on the real Stage31C recorded trajectory; not closed-loop performance. Return code 2 means no eligible candidate, not a physical safety event.
