# Stage 1: tracking-only shadow and raw speed interlock

This is an incremental deployment change, not a drive-ready state machine.
Offline v20 tracking candidate: N=10, Ts=80 ms, 0.05 <= vx <= 0.15 m/s,
calibrated steering bound. The recovered initial-head checkpoint must be
passed explicitly with the corresponding recovered evaluation config.

- Legacy nominal settings are unchanged. All native runner modes check
  the absolute speed in each CRC-valid TEL2 before odometry or duplicate
  filtering. Overspeed aborts the loop, cancels the pending proposal
  and uses the existing final STOP/ACK path in drive. Shadow/replay never
  transmits.
- Use examples/hardware_tracking_shadow.json to prepare positive-minimum
  tracking inputs. Native drive rejects those settings before serial open.
  Shadow waits for a healthy in-domain sample; it never substitutes a
  fictitious minimum speed for measured speed. After entry, any decoded
  speed outside the tracking interval faults. If no entry occurs, summary
  reason=tracking_not_started, exit code 2, zero control steps.
- The hardware session enforces its positive tracking domain at proposal
  time and marks mapped commands below the floor clipped. No new RUN
  commands are enabled.
- START/STOP handoff, bounded solver retry, independent MCU speed/watchdog
  guard, physical stop distance and real-time verification are still
  pending. The Pi guard is not an independent hardware cutoff: received
  telemetry may be delayed, and processing/serial/solver delays exist.
  Do not use this commit as permission to drive.

Tests: hardware_prepare_contract, hardware_serial_contract (includes
replay overspeed on duplicate sample, tracking entry/exit, stationary
gate and blocked drive), and the existing native hardware session checks.
Run CTest on the Pi with actuators disconnected before live shadow.
