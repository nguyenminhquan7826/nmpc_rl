# V11.5.8 HSE3 post-stop shadow capture — experimental
Base: V11.5.5Da, 1136353b4be9559492e0b3963b4dfa2710abcbd1.

This branch adds a replay and capture tool. The original HSE2 executable, hardware
launcher, model weights, firmware, corridor, servo and safety gates are unchanged.
**HSE3 never controls the car.** Two frozen HSE3 variants run after the original
HSE2 process exits, on accepted samples already logged. This is a hardware-data
collection campaign, not a closed-loop HSE3 test or new hardware approval.
No AprilTag feedback. Enter the raw tag pose as before.

## Pi: pre-test, then physical runs
Use the existing venv. Connect the verified HSE firmware and follow the existing
physical/emergency-stop preflight. Don't waive checks if any step fails.
```bash
source ~/Documents/nmpc_rl/deployment_cpp14/.venv/bin/activate
bash hse3/build.sh
bash tools/check_hse2.sh --pty
```
The standard PTY must complete successfully. All four modes use original
hardware launch and ARM/STOP sequence. Every call requests the initial pose
and physical preflight independently.
```bash
bash hse3/run.sh A fixed
bash hse3/run.sh A actor_adapt
bash hse3/run.sh A critic_adapt
bash hse3/run.sh A full_adapt
```
Repeat with B, C, D. A uses original V1155A LUT, B–D use legacy mapping.
For explicit previous A geometry experiment only, first run
`bash tools/check_hse2.sh --pty-geometry`, then `bash hse3/run.sh --geometry A fixed`
(and other modes once their original per-mode approval exists).
Do not mix geometry-on/off as one experimental group. Original constraints apply.
No CTE x2 option in this launcher. No new A-D live geometry or steering changes.

## Log/export
The original run directory and archive stay intact. A separate archive under
`hse3_captures/<run>_V1158_SHADOW.tar.gz` contains all raw files plus:
- hse3_post_stop/hse3_shadow.csv: exact matched per-packet old HSE2 pose and both HSE3 estimates at CG, speed, yaw rate, bias, NIS, rejects and steering residual.
- hse3_post_stop/hse3_shadow.json: calibration coefficients, baseline agreement,
  source terminal/STOP flags, source SHA256, native replay SHA256.
- If replay fails, replay_error.txt and raw files are retained.
A physical HSE2 FAIL is never changed to PASS even if replay succeeds.
The wrapper produces one archive per run. If interrupted before capture,
the original raw logs remain; manual offline replay can be run:
```bash
bash hse3/build.sh
python3 hse3/collect.py replay hardware_runs/<exact-run-folder> --out hse3_recovery_<unique>
```
Archive all new captures (including failed physical runs) and send with the
independent AprilTag CSVs. Record the route/mode and run ID on the camera PC.
Do not delete/relabel failed runs.
```bash
tar -czf ~/V1158_HSE3_PI_$(date +%Y%m%d_%H%M%S).tar.gz hse3_captures
```

## Offline evidence
Native unit tests pass. Both candidates replayed successfully on all 15 prior
BCD hardware logs and one geometry A log, including the solver-budget and
corridor failures. HSE2 baseline reproduces the original logged values to
1e-7 threshold. Corrupt log, duplicate output and negative geometry cases
are rejected. New Pi timing/closed-loop HSE3 tests are not claimed.
The original HSE3 and exploratory simple candidate are kept separate.
Simple candidate (.9577209124, -.0221458696, 0, 1.0127608249) was fitted on
historical data; it is not the route-specific cross-validation model and
has no new independent accuracy claim. Replay comparisons are not live
performance estimates. See README_BCD.md for the cross-route evaluation.
