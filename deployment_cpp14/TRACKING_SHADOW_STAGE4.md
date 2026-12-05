# Stage 4: integrated offline tracking transaction flow

The new TrackingFlow coordinator connects TrackingLifecycle to the real
HardwareSession. It is transport-independent and does not open a UART.
The native tracking-only DRIVE interlock remains active.

The coordinator initializes the tracking session only after startup
handoff. One proposal may become one outstanding command, and only its
matching successful armed ACK permits acceptance. Learning requires a
matching pose/telemetry sample, post-ACK encoder and IMU capture times,
and an eligible feedback interval around Ts. A fault or STOP cancels
pending learning without inventing terminal data. A normal STOP requires
disarm ACK and stationary feedback as in Stage 3.

The test uses the existing straight-path fixture and actual CasADi
HardwareSession in all four modes. Telemetry/ACK events are synthetic
structs, not physical measurements or an end-to-end UART transport test.
The fixture uses a one-step Actor horizon to exercise updates; this is
not a v20 performance evaluation. The test also checks missing ACK and
out-of-domain feedback without learning.

Run CTest; the new native flow test is invoked within
hardware_serial_contract. The transport still needs to integrate this
coordinator, enforce fresh selected samples, initial path alignment,
deadlines, and independent MCU safety. No permission to drive.
