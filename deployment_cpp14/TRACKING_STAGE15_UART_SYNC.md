# Stage 15 first raised-wheel attempt (fb00c93)

Observed: bench_invalid_tel before operator start; no ARM/RUN/proposal,
8 valid pre-sync samples ignored, STOP ACK and 3 stationary samples.
No evidence of solver or PID failure. Exact parser failure requires original
rx.log; do not infer CRC corruption solely from the summary.

Fix: STOP remains first command, no powered startup drain. Invalid TEL
before verified STOP ACK is counted/logged and ignored for state/readiness.
While disarmed after STOP ACK, at most three malformed TEL can revoke
readiness and operator permission. Three subsequent healthy samples and
new r required; no extension of the 120ms accepted-telemetry timeout.
All post-ARM malformed TEL still fault immediately, including during START,
tracking and STOP. Valid unsafe telemetry still faults. No changes to speed,
servo, step limits, PID or firmware. Raw log preserves original bytes.

Tests: operator PTY injects corrupt TEL before STOP ACK and while disarmed;
separate case corrupts TEL immediately after ARM ACK and requires no RUN,
FAULT STOP ACK and reported stationary. This is not a physical bench pass.

Run CTest first. Then do a logic-only readiness run with motor AND servo
power off, press q (not r) when ready. Expected operator_abort,
operator_start=0, startup_runs=0, stop_ack=1, stationary_confirmed=1.
Only after that result, verify physical bench conditions before a new
powered test. Do not reuse existing output directory.
