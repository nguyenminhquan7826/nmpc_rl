# Stage 9: neutral-only overspeed latch bench check

Build on Pi and run CTest first. This extends the existing neutral-only
hardware_watchdog_check with --overspeed-check. No change to watchdog mode,
PID, controller, firmware or physical tracking DRIVE lock.

Use STM32_IMU sensor-config-diagnostics commit 6b4035e or verified equivalent.
Disconnect motor AND servo power physically; logic/encoder stay powered.
Secure vehicle on a stable stand with wheel free. No other UART client.
Start with stationary wheels and a reset, unlatched MCU; run normally, not
halted in debugger. Never use motor power to create the overspeed.

./build/hardware_watchdog_check --confirm-disconnected --overspeed-check

After neutral_run_accepted=1, gently rotate the encoder-coupled wheel by hand.
The host sends only zero-speed / servo75 commands. At most 15 s to detect
the neutral RUN reason2/disarmed latch, maintaining telemetry and verifying
MCU ACK interval <250 ms to distinguish it from the ordinary 300 ms
watchdog. Stop rotating when latch_detected=1. STOP ACK, three stationary
samples (5 s cap), zero-speed ARM rejection reason2 with unchanged last
accepted sequence, then final STOP ACK. No positive speed commands,
no automatic restart, no learned transitions. A failed test must not
be retried with actuator power enabled.

Expected result=PASS_OVERSPEED_LATCH. Encoder samples are 10 ms and TEL2
40 ms, so peak_abs_tel_speed_mps and overspeed_tel_samples may miss the
actual triggering sample. ACK reason2 is shared with range rejection;
for these valid neutral commands on the specified firmware it is evidence
of a latch, not an independent readout of the latch variable. Also inspect
g_command_guard.speed_fault_latched=1, speed_faults=1 (fresh reset),
armed=0, reason=2 and motorSpeed=0 in CubeIDE while MCU running. The
test does not measure physical PWM, braking, or MCU cutoff latency.

PTY regression covers persistent latch, ordinary disarm rejection
and a mock firmware incorrectly clearing the latch on STOP.
Run the existing hardware_watchdog_contract and all CTest groups before
connecting real hardware.

## Diagnostic update

The bench prints accepted fresh TEL2 encoder speed, observed peak, signed
counts, delta, encoder timestamp/interval, and over-limit sample count about
every 250 ms while observing manual motion. It reports observation counts,
peak speed and start/latest counts on success **and failure**, including an
operator interrupt. These statistics are limited to the armed neutral test
window (not the later stationary verification); a zero observed peak does not
prove the encoder never saw a 10 ms transient. No thresholds or command
semantics changed. A mock unlatched MCU accepting neutral RUN during reported
overspeed is interrupted and must report FAIL with retained measurements.
If repeated accepted neutral RUNs coexist with reported overspeed, verify the
actual flashed firmware and inspect the latch/counter in CubeIDE; do not drive.
