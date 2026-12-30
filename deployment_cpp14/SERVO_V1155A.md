# V11.5.5A • Experimental static steering calibration

This branch selects the new map for HSE2 figure-eight A, in control PTY and hardware modes. The legacy capture, other routes and other estimators keep their original steering. Preserve the V11.4B2 HSE firmware. The command protocol still requires 75 when arming or stopping. Positive-speed startup moves through 73 to 72. Verify the linkage can safely return to 75 and the car rolls straight at 72 before collecting comparative runs.

The four 2026-12-30 A logs calibrated an effective bicycle angle with a 0.25 m wheelbase. The calibration used about 250 ms of temporal alignment. Runtime adds no delay or prediction. See calibrated_angle in src/hardware_control.cpp for the 13 tangent knots at 45, 50, …, 105. The table already includes the sign of the installation. The solver and applied steering use the same integer command map. Command 72 is pinned to zero. The fitted 45 endpoint exceeds 22.835397 degrees and is only used for interpolation. RUN uses 46–105 with asymmetric input bounds and the existing steering increment limit.

## Offline validation on the Pi

Disconnect propulsion. Start from deployment_cpp14 with the existing virtual environment active.

```bash
set -o pipefail
bash tools/check_hse2.sh --pty 2>&1 | tee check_v1155a.log
```

Require the final V1155A PASS before starting the experiment. Do not copy or edit approvals. A model change requires fresh validation. The optional --pty-x2 repeats the four trials for a separate 10 cm experiment. The initial comparison uses the standard 5 cm corridor for all modes. PTY supplies prescribed telemetry and tests protocol and timing. It does not measure steering or establish closed-loop stability.

## Physical comparison

Use an isolated clear course and independent emergency cutoff. Check front-wheel alignment, free travel and return to the protocol neutral with propulsion disconnected. Stop on binding or unexpected steering. Reconfirm pose from AprilTag before each run. Record the camera independently.

```bash
bash tools/run_hse2_hardware.sh A fixed
```

Inspect summary.txt for servo_mapping=V1155A, startup_servo_target=72, tracking_corridor_limit_m=0.05, reason=completed, route_goal_reached=1, stop_ack=1 and stationary_confirmed=1. Inspect camera tracking before proceeding to actor_adapt, critic_adapt and full_adapt individually. Keep V1155A archives separate from V1154. Compare matched runs at the same corridor and starting pose. The camera fit estimates curvature under load. It cannot establish mechanical center, backlash or the independent effect of localization errors. Switch back to the previous worktree and revalidate its own build for a baseline.
