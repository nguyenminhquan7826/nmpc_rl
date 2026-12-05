# Stage 14b preparation: operator gate and post-fault confirmation

Physical tracking remains locked. Stage13 injected overspeed ACK and restored
watchdog were observed on target; independent PWM output verification and
production image provenance are still required before raised-wheel tracking.

--tracking-bench-rehearsal is a PTY-only fixed-mode test with explicit pose,
<=8 tracking transitions and <=10s total runtime. Real-device restrictions
are unchanged. STOP synchronization and three healthy stationary samples
precede operator readiness. Only a subsequent r authorizes ARM. q aborts
without learning from the interrupted transaction. No automatic re-arm.
Same TrackingFlow, actual odometry input (synthetic on PTY), solver and logs.
This is preparation, not a released physical bench command.

On fault STOP ACK now starts an independent two-second settling observation;
three fresh healthy raw TEL2 samples with speed <=0.01 m/s in magnitude,
neutral reported servo, zero reported PWM and low yaw rate are required for
stationary_confirmed. This observation bypasses faulted odometry only to
verify reported stop; it cannot resume control or learn. A missing STOP ACK
still gets one bounded retry. All fault runs remain nonzero exit status even
if STOP and stationarity are confirmed. No physical PWM measurement claimed.
Exceptions retain best-effort STOP and cannot be considered verified stops.

STM32 motor.c maps PWM to TIM1 CH1/CH2, GPIO PA8/PA9 (see msp).
Confirm electrical zero-output with motor power isolated, appropriate
logic analyzer/scope and common ground, before and after STOP. To prove a
nonzero-to-zero transition use a separately reviewed limited bench test,
not an overspeed demand. No PID or controller weight changes.
