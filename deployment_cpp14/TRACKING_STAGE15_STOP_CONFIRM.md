# First powered raised-wheel trial: normal STOP confirmation follow-up

Observed at 3b0eb52 (stage15_bench_fixed_20261205_174703):
11 startup RUNs, 2/2 proposals and measured transitions, no missed slots,
max compute 1.85355 ms, peak measured 0.1003 m/s, no learning.
STOP30 at host 2.41721 s, reported PWM zero by 2.45609 s; encoder speed
zero at 2.53507 s but total_ticks increased by 5 since preceding sample.
Generic lifecycle reached Stopped at 2.61308 s; stricter count gate had
only 2 zero windows. Unnecessary FAULT and STOP31 followed. Fault STOP
confirmed stationarity. Overall run not PASS; preserve logs.

Fix: keep transport disarmed and observe fresh post-ACK encoder windows
until generic Stopped AND 3 consecutive zero-count/zero-output windows.
First post-ACK sample is baseline, no credit for pre-ACK window.
No extra RUN, no learning, no automatic re-arm. Keep original 2s STOP
deadline, accepted telemetry timeout and raw safety guards; FAULT on timeout.
Same policy in PTY operator rehearsal; regression includes coast with
instantaneous zero speed but cumulative ticks increment. Assert no third
STOP or FAULT and exact transition count. No speed/step/active-time
limit changes and no PID, firmware, model or weight changes.

Run full CTest before repeating the same 2-step raised-wheel test.
Never use floor driving; physical motor cutoff, secure raised wheels,
servo disconnected, production firmware verified. Reported PWM is not
an independent electrical measurement. Encoder-equivalent travel on
bench is not ground trajectory tracking evidence.
