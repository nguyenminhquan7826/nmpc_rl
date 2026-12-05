# Stage 10b: free-running PTY timing and bounded phase trim

The tracking-only physical DRIVE interlock remains unchanged. Extend the
guarded PTY path, not the physical UART path. The 80 ms schedule retains
its epoch and allows at most +/-3 ms phase correction per accepted
selected feedback; missing samples cannot be caught up or hidden by trim.
Encoder and IMU interval and post-ACK acquisition requirements stay.
Raw speed floor and TEL2 health are checked even before odometry rejection.

The transmit admission check includes prior feedback/learning, proposal
and mapping from the selected sample receipt; reserve 20 ms from the
80 ms cycle before a RUN. This is not preemptive or hard real-time.
Log max compute time, total and max phase trim, intermediate samples,
missed slots. --tracking-pty-steps (1..1000) is only accepted with
--tracking-pty-test, which still checks Linux devpts before writes.

Regression: virtual 1000 slots at +/-2.5% host period offset; actual
PTY mock streams TEL2 independently every 41 ms with 40 ms MCU increments,
32 fixed-mode transitions. No physical actuator, synthetic velocity and
zero encoder counts, not a vehicle model or v20 benchmark. Existing four
mode short tests and fault tests remain. Candidate 3 ms phase trim and
25 ms grace require physical timing evidence. No changes to PID, firmware,
model, checkpoint or production drive. Overspeed latch hardware verification
and full real-input shadow still pending.
