# Raised-wheel STOP recoil regression

Second physical trial at 9f4fcbf completed 2/2 transitions, no missed
slots, max compute 1.61829 ms. STOP43 ACK armed=0 reason=0 MCU 2739061.
TEL68479 MCU enc 2739160: speed -0.0084 m/s, delta_ticks -1, total 2204,
PWM 0, servo 75, status 5 error 0, valid flags and fresh IMU.
Next TEL total 2203, then stationary. Strict forward-only guard rejected
the first negative sample. Overall trial faulted; emergency STOP confirmed.

Allow a bounded signed observation down to -0.01 m/s ONLY for operator
bench/rehearsal after matching normal disarm ACK, both acquisitions newer
than ACK and neutral reported outputs for reverse. Bench count speed and
full window remain checked; negative window allowed only when both endpoints
are post-ACK and current reported PWM zero/servo neutral. Never command
reverse. START/TRACKING, neutral HIL and generic DRIVE gates unchanged.
No credit toward 3 zero encoder windows for a reverse sample or a change
in total ticks. Existing 2s STOP limit and telemetry deadlines unchanged.
Fix console physical transition count and log safety detail/recoil samples.

Regression: lifecycle reverse START/pre-ACK/large negative fault; accepted
post-ACK single count; bench guard unit checks; PTY coast+recoil scenario.
Build and CTest before repeating identical restricted 2-step bench with
secure raised wheels, servo power disconnected, verified production MCU
and independent cutoff. No floor motion or additional step release.
No PID, solver, firmware or Q/R/P changes. No physical PWM proof.
