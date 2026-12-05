# Stage 12a: physical neutral scheduler preflight
The same serial loop and TrackingSlots used for PTY now have a separate
neutral preflight mode. It requires explicit input paths, output, device,
--tracking-neutral-preflight and --confirm-disconnected. Physically remove
motor AND servo power, keep logic and sensors powered, secure vehicle,
no other serial client. Not DRIVE. Serial::send itself permits only
canonical ARM/RUN/STOP with speed zero and servo75 in this mode.
No NMPC proposal, startup ramp, or Actor/Critic update is called.
Initial STOP may be retried twice; ARM/RUN are never retried. 
After ARM and fresh stationary TEL2, select both encoder and IMU at 80ms
intervals, require matching RUN ACK and post-ACK sample, bounded phase
trim. Complete 48 neutral transitions, STOP, then 3 stationary samples.
Any motion/invalid output, health fault, deadline or ACK rejection aborts.
Fault STOP ACK alone is not physical stationarity.
Use existing v20 prepared files. Example:
    ./build/hardware_runner --model hardware_inputs_v20_timing/initial.model --settings hardware_inputs_v20_timing/hardware.settings --reference hardware_inputs_v20_timing/reference.csv --output hardware_runs/stage12_neutral_01 --device /dev/ttyACM0 --mode fixed --tracking-neutral-preflight --confirm-disconnected --duration 12
Expect neutral_transitions=48, tracking_transitions=0, actor_updates=0,
critic_updates=0, tracking_missed_slots=0, stop_ack=1, stationary_confirmed=1.
The legacy tracking-only DRIVE interlock is untouched. PTY regression
covers the measured 39.2ms host / 40ms MCU clock case for neutral commands.
This is not moving vehicle, solver timing, or overspeed latch evidence.
