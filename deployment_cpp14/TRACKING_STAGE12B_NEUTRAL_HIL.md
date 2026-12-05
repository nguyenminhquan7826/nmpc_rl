# Stage 12b: real UART neutral HIL, virtual feedback only

Stage 12a validated real neutral ACK scheduling. This test adds the actual
TrackingFlow, startup handoff, NMPC, and learning workload to that same
UART loop, while keeping all physical commands at speed0 and servo75.
Requires --tracking-neutral-preflight --confirm-disconnected and the
additional --tracking-neutral-hil flag. Both motor AND servo power must
remain physically disconnected, vehicle secure, no other serial client.
The independent Serial::send neutral gate is unchanged. No DRIVE.

Real TEL2 health, timestamps, odometry and physical neutral output are
checked independently. Only the copied feedback for TrackingFlow uses an
ideal speed/steering response and simple bicycle pose integration; virtual
motion never goes to the physical UART. ACK confirms the actual neutral
frame, not a real NMPC actuation. Only a matching accepted ACK changes
the virtual commanded state; the synthetic plant is not calibrated
dynamics and has no physical PID response. Use straight 2m v20 input.
Logs: rx.log and tx.log are physical wire data; virtual_commands.csv
explicitly separates virtual command and actual neutral frame. Summary
virtual_tracking_transitions counts simulated transitions only, not
physical learning; final.model is a test artifact and must not be reused
as the initial model for physical trials.

Run CTest before connecting board. PTY test covers neutral HIL and a
physical motion fault; no positive physical command allowed. Then run
each mode separately with the prepared v20 input files and 48 steps:

    ./build/hardware_runner --model hardware_inputs_v20_timing/initial.model --settings hardware_inputs_v20_timing/hardware.settings --reference hardware_inputs_v20_timing/reference.csv --output hardware_runs/stage12_hil_fixed_01 --device /dev/ttyACM0 --mode fixed --tracking-neutral-preflight --confirm-disconnected --tracking-neutral-hil --tracking-pty-steps 48 --duration 12

Expected virtual_tracking_transitions=48, tracking_transitions=0,
tracking_missed_slots=0, stop_ack=1, stationary_confirmed=1, max compute
<60ms, Actor/Critic updates as Stage11a. Faults remain failures, no
automatic retry or model carry-over. No actual movement or hardware
overspeed latch proof. Real DRIVE lock, firmware, PID and research
settings remain unchanged.
