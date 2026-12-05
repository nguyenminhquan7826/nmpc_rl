# Stage 14a: auditable tracking runtime, pre-release only

Same guarded PTY/neutral HIL loop; positive physical TRACKING DRIVE remains
blocked. Stage 13 target overspeed latch and actual actuator stop evidence
are still prerequisites. No change to PID, firmware, model, Q/R/P or learning.

Snapshot initial.model/settings.txt/reference.csv. Log raw observed state,
proposal, accepted transition and parsed ACK independently. Each proposal
records planned sequence, source sample, Q/R/P, input, reference, error,
solver diagnostics and proposal time. Only a completed feedback transaction
writes a learning row, including command sequence and MCU before/after/ACK
timestamps, reward, TD, update norms/times and next state. A planned seq
does not prove transmission: check tx.log and matching ACK. In HIL all
transition and control rows are explicitly virtual_hil; tracking_states.csv
contains the real measured pose/output (PTY rows are synthetic). Never mix
these with actual vehicle tracking metrics. Summary adds absolute slot
phase error, counts of proposals/transitions and fault STOP attempts.

SIGINT checks before processing a frame or sending next RUN; no learning
from an interrupted outstanding transaction. Fault STOP retries once on
missing ACK with unchanged 100ms timeout; no ARM/RUN retry or rearm.
Exception/destructor STOP remains best-effort, not confirmed physical stop.
Logging is included in subsequent compute deadline checks; not hard RT.
PTY regression validates command/feedback joins, no transition on faults,
SIGINT and lost first fault STOP ACK. Group timeout 45s (not control timeout).
Build and CTest on Pi; then one full_adapt neutral HIL run to verify trace
and timing with motor AND servo disconnected. Do not release physical drive.
