# Automated low-speed encoder bench (Stage 9 diagnostic)
Separate native executable. Does not modify the neutral-only watchdog
tool or enable tracking DRIVE. Fixed 0.03 m/s pulse for a nominal 400 ms
window, refreshed by ACK-gated RUN. No automatic speed escalation, no
rearm after fault, no NMPC or learning. Serial/scheduling delays apply.

Before use: verified STM32 6b4035e or equivalent, secure vehicle with all
driven wheels freely raised, servo power disconnected, accessible physical
motor cutoff, operator present, no one near moving wheels. Never run on
floor. If abnormal motion or STOP failure, cut motor power. Use only
after CTest and neutral watchdog checks pass.

./build/hardware_motor_bench --confirm-wheels-raised-and-cutoff-ready

Host checks accepted TEL2 samples during pulse, reported and encoder-derived
speed >=0.10 m/s, reverse < -0.01 m/s, sensor health, ACK and freshness.
STM32 0.15 m/s latch unchanged. Logs signed speed from delta ticks and
actual encoder interval, average from total count differences, sampled
peaks, disagreement and encoder distance (wheel travel, not vehicle travel).
STOP ACK and three stationary TEL2 samples on normal completion.
On fault, STOP and exit nonzero; no rearm. Peak telemetry may miss 10 ms
encoder samples or samples during STOP ACK. This test does NOT intentionally
cause overspeed; PASS does not verify the hardware overspeed latch.
Inspect latch in CubeIDE if MCU rejects valid RUN with reason2.
PTY checks normal, host speed/direction faults, no motion and MCU rejection.
No PID gains or firmware changes.

## STOP ACK regression fix
Consume the completed telemetry line before validation so a thrown speed,
direction or health guard cannot concatenate it with the next ACK. Both
bench tools retry STOP at most once on shutdown, with the same 100 ms ACK
window per attempt; no ARM or RUN retry. A missing STOP ACK remains a
failure requiring the independent power cutoff. PTY checks first-try STOP
ACK after guard exceptions and a deliberately lost first shutdown ACK.
