# V11.5.9AB.1 — asynchronous TEL2 timestamp hotfix

Packet 8962 (B Fixed, 2027-01-02) stopped before ARM: encoder 358480 ms,
IMU 358481 ms, TX 358481 ms. Original HSE2 rejected at unsigned subtraction
and would also reject at its IMU-before-encoder check. HSE3 had the same
assumption. The source firmware and raw timestamps are not modified.

Both filters now share a modular signed difference and chronological timing
plan. The fusion epoch is the later of the two sample timestamps. In the
normal IMU-before-encoder case the original prediction/update order is
preserved; with the observed forward skew of 1 ms, predict to encoder, update
encoder speed, then predict to IMU and update gyro/heading. The next packet
starts from that later epoch, so no interval is double-counted. Encoder speed
continues to use the encoder timestamp/count history. HSE3 travel integration
uses the fused epoch elapsed time. HSE2 still supplies the controller;
HSE3/steering candidate remain post-stop shadow only.

The historical maximum IMU age of 50 ms is unchanged. Only the observed 1 ms
forward skew is admitted. Larger forward skew, invalid chronology, duplicate
or reversed timestamps, missing sequence, or sensor/epoch interval >200 ms
are still rejected. Upstream serial freshness, read consistency, guards,
clock screen, solver, steering mappings, Q/R/P/LR/gamma and firmware are
unchanged. This is not a general out-of-sequence-measurement EKF.

On filter fault, store one failing telemetry/pose snapshot in memory and
write hse2_fault.csv after STOP supervision; raw rx.log remains authoritative.
Summary includes hse2_fault_detail, hse2_fault_packet and
hse2_imu_newer_rows. No new file write before STOP. HSE2 accepted-row logs
remain replay compatible. New captures use the V1159AB1 suffix.

Offline gate runs a native shared regression (CRC-protected 8952–8962,
alternating skew during motion, rollover, positive covariance, invalid
interval/sequence/overskew) in addition to historical golden replay and
existing tests. HSE2 PTY sends both timestamp orders and requires positive
hse2_imu_newer_rows on successful full-route rehearsal.

On Pi, update the branch and run:
    bash hse3/build.sh
    bash tools/check_hse2.sh --pty
Do not operate the vehicle if any test or normal hardware preflight fails.
Repeat only B Fixed, B Full, C Fixed, C Actor, D Fixed, D Full; save failed
runs and independent AprilTag logs as before.

Validation on development host: hardware runner and native replays compiled;
CRC regression 8952–8962, moving alternating skew/rollover/covariance/fault
tests, original HSE2 golden replay, A–D synthetic, HSE3 unit tests passed.
18 V1158 run logs (21,602 accepted rows) replayed exactly (max absolute
difference 0; no accepted +1 ms sample in historical logs).
Full realtime PTY fixed A on the shared host stopped at
tracking_slot_sample_invalid (66 ms telemetry arrival gap); 3 IMU-newer
samples accepted, HSE2 valid, STOP acknowledged. Full Pi PTY remains required.
