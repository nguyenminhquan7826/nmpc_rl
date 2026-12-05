# Stage 15c: bounded 10-transition raised-wheel Fixed NMPC

Observed PASS at 27cc6e2, run stage15_bench_fixed_20261205_175930:
CTest 22/22, 49.50 s. Ten START RUN, two completed physical encoder
transitions, no missed slots, max compute 2.61441 ms, measured peak
0.0919 m/s. Normal STOP and three zero-count windows, no fault STOP.
STOP sent host 5.79141 s; third count window host 6.02629 s (235 ms).
No negative recoil sample in this physical run; bounded post-ACK recoil
remains covered by PTY regression, not demonstrated again physically.

Only extend bench step bound from 2 to 10, and PTY operator rehearsal
from 8 to 10. Add requested_tracking_steps to summary and regressions
for invalid bounds. Nominal 10 transitions = 0.8 s; total active time
still capped at 2.5 s and overall 10 s. No changes to firmware, PID,
model, Q/R/P, learning mode, safety thresholds, or STOP confirmation.
Do not bypass a guard if trial terminates before ten transitions.

Verify full CTest before powered test. Use verified production firmware,
secure raised wheels, servo power disconnected and independent motor
cutoff ready. Fixed mode only, --tracking-bench-steps 10; all other
arguments unchanged. No floor driving, no increased speed limit.
Keep prior logs. Expect completed, 10 logged proposals and transitions,
zero missed slots/fault STOP, stationary_confirmed=1. Record actual
encoder speed, not ground speed or trajectory tracking performance.
