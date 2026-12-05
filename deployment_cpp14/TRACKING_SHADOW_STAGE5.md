# Stage 5: PTY-only wire integration

The hardware runner now has an explicit Linux --tracking-pty-test path.
It requires explicit model/settings/reference/output and a devpts slave
(/dev/pts/N), checks both path and opened file descriptor before enabling
writes, and cannot be combined with --drive. The physical tracking DRIVE
interlock remains active. This path is intentionally not the real drive
scheduler and does not enable any physical UART.

The test path uses existing CTL framing, ACK and TEL2 parsing, odometry,
TrackingFlow, and the actual CasADi HardwareSession. It checks sync STOP,
ARM, post-ACK startup, initial path alignment (candidate 0.15 m / 0.15 rad),
two accepted tracking transitions, then disarm and stationary feedback.
Faults cancel the pending transaction and send STOP without further RUN.
A fault STOP ACK alone does not count as physical stationary confirmation.

The new tracking_pty_contract uses a Python mock MCU on a pseudo-terminal.
It exercises all four modes, missing ACK, overspeed and rejection of a
non-PTY path. Its synthetic speed and zero encoder ticks do not model the
motor or demonstrate physical safety. The fixture uses N=5 and Actor
horizon=1, not a v20 performance benchmark. CTest remains the next gate.
The physical runner still needs integration with the production scheduler,
independent STM32 cutoff and bench verification before DRIVE.
