# V11.5.9A/B — solver recovery and asymmetric steering diagnostics
Based on V11.5.8 f4ca456. HSE2 continues to control the car; HSE3 and the new
steering model are post-STOP replay only. No changes to firmware, physical
limits, Q/R/Qf, learning rates, clock, or live steering mapping.

## A: bounded solver recovery
Positive-speed NMPC tracking uses at most 100 QRQP iterations per QP.
The existing single retry, 60 ms solve budget, feasibility checks, STOP
supervision and hard constraints are retained. The cap is not a hard real-time
timeout; if the retry fails or the deadline is exceeded the original STOP
path applies. Abnormal solver attempts are written after STOP to
solver_attempts.csv and solver_case_*.txt (up to 16 recovered proposals plus
the terminal failed proposal); case files contain the exact inputs, bounds,
guess, Q/R/P and policy. Keep the originals even for failed runs.
Build target v1159_solver_probe replays cases without hardware:
```bash
build/v1159_solver_probe --case PATH_TO_CASE
build/v1159_solver_probe --case PATH_TO_CASE --legacy
build/v1159_solver_probe --history RUN_DIRECTORY
```
Historical replay reconstructs warm starts, not exact past solver inputs.
On x86 CasADi 3.8.2, 650 historical proposals (B Full, C Actor, D Full):
legacy policy 649/650, capped policy with existing retry 650/650.
C Actor reconstructed proposal 157 recovered on retry in ~17 ms; legacy
failed in ~72 ms. B Full and D Full original failures were not reproduced.

## B: shadow candidate, not physical wheel angle calibration
Fit separately for A/V1155A and B-D/legacy using paired camera and Pi logs
from V1158. The correction is an effective curvature model, not measured
steering angle. The 160 ms delay is assumed; stationary-angle verification
and independent holdout are still needed. A has just two steady right-turn
samples, so the model must not be enabled for control. The candidate is frozen
in steering_candidate.json. No AprilTag feedback during runs. After STOP,
hse3/run.sh archives original evidence, HSE3 replays, and steering_v1159b
diagnostics. For earlier runs:
```bash
python3 v1159/steering_shadow.py --help
```
Candidate-vs-nominal gyro residual is a diagnostic, not independent proof of
pose accuracy. An offline fit must not replace the independently measured
AprilTag result or conceal unsuccessful controller runs.

## Raspberry Pi
Keep the prior venv and firmware. Use a separate worktree for this commit.
```bash
source ~/Documents/nmpc_rl/deployment_cpp14/.venv/bin/activate
bash hse3/build.sh
bash tools/check_hse2.sh --pty
```
Do not run on hardware if PTY or physical preflight fails. First reproduce
B Full, C Actor, D Full with original mapping and existing limits:
```bash
bash hse3/run.sh B full_adapt
bash hse3/run.sh C actor_adapt
bash hse3/run.sh D full_adapt
```
For an A geometry-on comparison, run the separate gate:
```bash
bash tools/check_hse2.sh --pty-geometry
bash hse3/run.sh --geometry A fixed
bash hse3/run.sh --geometry A actor_adapt
bash hse3/run.sh --geometry A critic_adapt
bash hse3/run.sh --geometry A full_adapt
```
Geometry approval replaces standard approval; rerun the standard PTY before
returning to B-D. Do not mix geometry-on/off in a single comparison. Each
run requires manual raw camera pose and normal safety checks. Obtain a static
servo bench measurement with motor disconnected and no forced steering,
then compare independent AprilTag records against HSE2/HSE3 and the new
steering shadow. Never relax existing guards to claim a successful run.
