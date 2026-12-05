# Stage 11a: actual v20 model timing on Pi, PTY only

Use the recovered initial-head checkpoint, not the missing original frozen
v20 weights. Prepare explicit N10/Ts80ms/vx[.05,.15] hardware inputs with the
straight 2 m reference. No original-head recovery claim. From deployment_cpp14:

    REC=results_v20/recovered_initial_heads
    python tools/hardware_trial.py prepare --checkpoint "$REC/checkpoint_recovered_initial_heads.npz" --config "$REC/B_hairpin_slalom_evaluation_config.json" --reference examples/reference_straight_2m.csv --hardware examples/hardware_tracking_shadow.json --output hardware_inputs_v20_timing --start initial_heads --horizon 20
    python tools/v20_pty_timing.py --inputs hardware_inputs_v20_timing --output offline_validation/v20_pty_timing_01

The tool checks hashes and model/solver configuration, runs 48 transitions
per mode through native PTY tracking flow with independent 40 ms virtual
TEL2, simple kinematic pose integration and ideal immediate speed response.
This is not vehicle dynamics, motor/PID modeling, or route accuracy evidence.
48 transitions are intended to exercise at least one full-horizon Actor
update. A failure, including solver infeasibility, remains a failure; no
automatic retry, settings relaxation or mode continuation within a trial.
All four independent trials log results including failures. Check
summary.csv and mode-specific logs. No physical serial device option.
The physical tracking DRIVE interlock is unchanged.

Separately with motor and servo power disconnected, record real stationary
TEL2 and host receipt times via RX-only telemetry_rx (no CTL/ARM/RUN):

    mkdir -p hardware_runs/stage11_rx_01
    ./build/telemetry_rx --device /dev/ttyACM0 --duration 20 --startup-discard-ms 1000 --host-timestamps --diagnostics --output hardware_runs/stage11_rx_01/state.csv --raw-log hardware_runs/stage11_rx_01/rx.log

This measures communication/sensor timing only, not NMPC solve timing.
At standstill the positive speed floor prohibits a tracking solve. Do not
run a physical drive or deliberately overspeed to obtain a moving sample.
PID, firmware, Q/R/P, learning settings and real-drive lock unchanged.
