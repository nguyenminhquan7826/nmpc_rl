# Stage 3: offline lifecycle contract and tracking handoff

Stage 1's native tracking-only DRIVE interlock remains active. This commit
adds a pure C++14 state machine, independent of UART, and tests its event
contract before connecting it to the live runner. It sends no real commands.

IDLE -> START (verified ARM, fresh stationary sample) -> TRACKING
(three consecutive post-ACK startup feedbacks in entry band) -> STOP
(disarm ACK and three stationary post-ACK samples) -> STOPPED.
Fault is latched; no automatic restart. Faults require the transport's
independent emergency STOP path. ACK sequence and post-ACK encoder/IMU
timestamps are checked; duplicate samples cannot advance the lifecycle.
The caller must still enforce the actual transport scheduler and deadlines.

Candidate settings for dry-run only: neutral servo, request ramp 0.01 m/s
per 80 ms slot up to 0.08 m/s, entry band 0.07..0.10 m/s, three feedback
samples, 5 s startup cap, 2 s normal stop cap, 100 ms ACK and 120 ms
feedback timeout. These are proposed supervisory parameters, not measured
motor behavior or PID retuning. STOP is the existing zero/neutral disarm;
a STOP ACK alone does not prove stationary wheels.

HardwareSession::initialize_tracking transfers the last acknowledged
startup request and its pre-command measured vx into previous acceleration
via the existing speed mapping, resets warm start and reference projection,
and requires a fresh session. It does not mutate RL weights. Tracking
feedback outside the domain is rejected before learning. The handoff is
not yet called by hardware_runner, and does not assert path alignment;
live integration must verify initial position/heading/progress, servo
settling, feedback timing, and the independent MCU speed/watchdog guard.

Run CTest (tracking_lifecycle_contract is new). These are offline event
tests, not proof of physical startup, braking, solver timing or safe drive.
