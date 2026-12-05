# Stage 11b: stationary RX capture audit
The original telemetry_rx counts CRC-valid non-TEL frames as invalid.
STM32 UARTDIAG,1 contains a timestamp plus 13 uint32 fields, sent only
while disarmed. Do not infer corruption from unsupported TEL version.
Keep the original capture and use the independent offline audit:

    python tests/test_tracking_rx_audit.py
    python tools/audit_tracking_rx.py hardware_runs/stage11_rx_01/rx.log hardware_runs/stage11_rx_01/state.csv --output hardware_runs/stage11_rx_01/tracking_rx_audit.json

Original capture used default gyro sign (-1). No physical device is opened.
Report separately CRC/format failures, valid UARTDIAG, ACK, TEL candidates,
trailing fragment, mapping, health, packet gaps, host gaps and both MCU
65..95 ms two-packet intervals. A tail fragment is expected on capture
cutoff. Strict stationary checks are screening criteria, not a validated
drive admission policy. Host timestamp is per OS read batch; span ratio
is not clock calibration, and no ACK/actual command is present.
No change to firmware, C++ or real-drive lock.
