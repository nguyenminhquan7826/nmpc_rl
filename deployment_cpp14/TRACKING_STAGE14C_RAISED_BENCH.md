# Stage 14c: restricted physical fixed NMPC bench

Only secure raised wheels; servo power physically disconnected; motor cutoff
within reach, second operator preferred. Never run on floor. Verify restored
production firmware 6b4035e (clean ELF without injection macro, actually
flashed); no external PWM waveform verification available. Inspect TIM1
CCR1/CCR2 at rest with logic power only. Do not halt the MCU during motor test.
No changes to PID, firmware, Q/R/P, model or NMPC bounds.

New explicit transport --tracking-raised-bench, requires confirmation,
fixed mode, explicit initial pose and inputs, /dev/ttyACM0 character device,
straight 0.1 m/s reference, N=10, Ts=80ms, existing 60/100/120ms timing
profile, 1-2 tracking steps, <=10s total; operator r after fresh STOP and
3 ready samples, q/Ctrl+C abort. No generic DRIVE unlock. Physical telemetry
and odometry only, no virtual plant. Extra independent bench limits:
request <=0.10 m/s, servo=75 only, measured and count/window speed <0.12
m/s, no reverse, low yaw rate, 2.5s active deadline. A rejected candidate
causes STOP rather than clipping. STOP observes three zero-count samples
in addition to usual reported stationarity. Fault stays fault even if stopped.
Any exception/transport loss requires independent motor cutoff.
No real-time or physical PWM latency guarantee.

Run CTest first. New CLI rejection and bench policy unit cases; existing
operator PTY rehearsal covers shared lifecycle. Physical transport itself
requires target test. Output source raised_wheel_encoder: encoder-equivalent
travel, NOT actual floor pose/CTE or paper tracking results.
