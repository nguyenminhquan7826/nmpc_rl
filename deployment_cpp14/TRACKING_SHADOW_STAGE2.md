# Stage 2: bounded tracking-only solver retry

The stage 1 tracking-only drive interlock remains active. Positive minimum
speed profiles use at most two solves per proposal. A primary failure may
retry with a fresh curvature-based RK4 rollout, clamped to absolute and
per-sample input bounds. This is an initial guess, not a guaranteed feasible
trajectory. The state, previous command, reference, Q/R/P and Actor sample
are unchanged. No extra learning or proposal. No old control is reused on
failure. Legacy zero-minimum profiles retain one solve.

Admission uses elapsed whole-proposal time and reserves max(5 ms, measured
primary solve time) + 5 ms before starting a rebuild and checks again after
rebuild. Success arriving at/after the 60 ms configured budget is rejected.
This is a conservative admission heuristic, **not a hard real-time timeout**:
CasADi's synchronous solve cannot be interrupted by this policy. Runner
deadline/STOP behavior is retained. No new actuator paths are enabled.

control.csv appends solver_attempts, solver_primary_success, solver_primary_ms,
solver_primary_status, solver_final_status, solver_max_violation,
retry_skipped_budget, retry_budget_exceeded. summary.txt counts attempted
retries, recovered solves, skipped retries, and budget overruns.
CTest exercises policy branches using a deterministic fake clock/solver,
native tracking session smoke test, and replay logging. Real solver retry
recovery rate and Pi timing still require measurement. START/STOP handoff,
MCU independent cutoff and physical validation remain pending.
