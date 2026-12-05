# Stage 10a: fixed-epoch tracking slot scheduler (PTY only)

No physical DRIVE access is enabled. The existing PTY test path anchors
the first tracking slot at handoff, then advances the host epoch by Ts
rather than rescheduling from solver completion. Encoder and IMU sample
intervals must both be within 65..95 ms. Intermediate samples still go
through the safety/flow checks but cannot create learning transitions.
The host candidate slot tolerance is 25 ms; a missed slot faults, never
sends a burst of catch-up RUNs. Proposal retains its existing 60 ms
budget and must be ready before the next nominal slot. These are admission
checks, not preemptive real-time enforcement. Only a selected post-ACK
feedback advances a slot. Normal stop additionally requires reported PWM0.

PTY tests send 40 ms intermediate and 80 ms selected feedback for all
four modes, plus missing ACK, overspeed and a missing selected slot.
Startup still uses the existing synthetic event fixture. Unit tests
exercise fixed epoch, late proposal, timestamp skew, and invalid interval.
New summary fields record intermediate samples, missed slots, host slot
lateness and proposal time. The two-step PTY fixture remains N=5/horizon1,
not v20 performance validation. Production scheduler integration, full
free-running telemetry/HIL timing, and independent overspeed latch
verification remain pending. PID, MCU firmware, model and learning
settings unchanged.
