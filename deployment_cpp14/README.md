# Pi 5 C++14 deployment components

[Nhập tay vị trí xuất phát từ AprilTag, không dùng UDP](MANUAL_START.md)

[Khởi tạo một lần bằng AprilTag cho A–D](APRILTAG_START.md)

[Stage39 – Ước lượng trạng thái tại tâm tag, kiểm tra PTY và so sánh AprilTag](GROUND_ESTIMATOR.md)

`telemetry_rx` remains RX-only. The new `hardware_runner` connects real TEL2
odometry to native four-mode NMPC and guarded STM32 commands. It defaults to
shadow (no TX, no learning from unapplied commands); `--drive` is explicit.
See [the hardware experiment workflow](HARDWARE_EXPERIMENT.md). Native solver
requires CasADi; on-Pi timing and physical closed-loop/AprilTag validation remain
pending. Offline parity runners remain available and unchanged.

## Build all native programs with CMake

From the **repository root**, on Raspberry Pi OS/Linux/WSL:

```bash
python3 -m pip install casadi==3.7.2
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure
```

Install a C++14 compiler and CMake >=3.16 first (on Debian/Ubuntu/Pi OS,
`sudo apt install build-essential cmake`). CMake first searches for an installed
CasADi C++ SDK, then optionally discovers the native SDK in your Python wheel.
If using a virtual environment, activate it before configuring, or select its
interpreter with `-DNMPC_CASADI_PYTHON=/path/to/venv/bin/python`. For a separate
native SDK, pass `-Dcasadi_DIR=/path/to/casadi/cmake`. The SDK/libraries must match
the machine's architecture; x86 libraries cannot run on Pi aarch64.

Executables go directly inside `build/`:

```
build/
  telemetry_rx
  fixed_nmpc_probe
  actor_critic_probe
  online_controller_probe
  four_mode_probe
  test_telemetry
  test_online_contract
```

The repository-root CMake enables the NMPC/four-mode targets by default.
`-DBUILD_FIXED_NMPC=OFF` builds telemetry and the online-learning core without
CasADi. Existing `cmake -S deployment_cpp14 -B ...` usage is retained, with its
previous dependency-free default. Out-of-source build directories are created
by CMake automatically. The standard Linux executables have no `.exe` suffix.

Use the root-built runner explicitly for a trial:

```bash
python3 deployment_cpp14/tools/run_offline_trial.py --binary build/four_mode_probe --checkpoint nmpc_casadi/results_v11_best/checkpoint_best_frozen.npz --output native_trial_01 --steps 80 --seed 0 --horizon 20
```

## Build on Raspberry Pi OS (Linux)

From the repository root:

```bash
mkdir -p deployment_cpp14/build
g++ -std=c++14 -O2 -Wall -Wextra -Wpedantic -Ideployment_cpp14/include deployment_cpp14/src/telemetry.cpp deployment_cpp14/src/telemetry_rx.cpp -o deployment_cpp14/build/telemetry_rx
g++ -std=c++14 -O2 -Wall -Wextra -Wpedantic -Ideployment_cpp14/include deployment_cpp14/src/telemetry.cpp deployment_cpp14/tests/test_telemetry.cpp -o deployment_cpp14/build/test_telemetry
deployment_cpp14/build/test_telemetry
```

Alternatively, with CMake installed:

```bash
cmake -S deployment_cpp14 -B deployment_cpp14/build -DCMAKE_BUILD_TYPE=Release
cmake --build deployment_cpp14/build -j2
ctest --test-dir deployment_cpp14/build --output-on-failure
```

Host serial/framing integration test (Python standard library, not needed on
the target runtime):

```bash
python3 deployment_cpp14/tests/test_rx.py deployment_cpp14/build/telemetry_rx
```

## Receive from STM32 or replay

Use the device path on your Pi (not necessarily /dev/ttyUSB0); no other
application may consume that serial stream simultaneously. User must have
serial read/configuration permissions, typically the dialout group.

```bash
deployment_cpp14/build/telemetry_rx --device /dev/ttyUSB0 --duration 30 --raw-log tel_run01.log --output pose_run01.csv --x0 0 --y0 0 --yaw0-deg 0
deployment_cpp14/build/telemetry_rx --input tel_run01.log --output pose_replay01.csv --x0 0 --y0 0 --yaw0-deg 0
```

Live serial capture first flushes queued input and drains incoming bytes for
**500 ms by default**, then flushes again and skips through the next newline.
This prevents an old ST-Link/USB FIFO fragment from initializing odometry just
before the first current frame creates a huge timestamp gap. Keep the vehicle
at its known initial pose during startup. A stderr message `Serial capture
started after ... ms startup discard` marks the start of the duration window;
wait for this message and keep still briefly before a movement trial.

Use `--startup-discard-ms 1000` for a longer initial drain, or 0 to disable the
startup grace period for diagnostics. The allowed range is 0–10000 ms. The
host input queue is still flushed at opening when grace is 0. The option does
not alter file replay: `--input` always processes every saved byte. Raw logs
contain only retained bytes after initial synchronization, so replay reproduces
the CSV. `startup_discarded_read_bytes` counts bytes actively read/discarded;
additional bytes removed by tcflush are not counted.

Startup draining mitigates buffered bursts; without clock synchronization it
cannot prove absolute host freshness or recover unknown movement across an
in-run gap. The existing >200 ms gap latch stays active throughout capture.
No automatic pose reset/rebase is introduced. Old CSV files with latched
odometry cannot be made valid by this fix; start a new measurement at a known
pose. The receiver remains RX-only and emits no application commands.

Serial startup and replay regression test:

```bash
python3 deployment_cpp14/tests/test_rx_startup.py build/telemetry_rx
```

Choose new output paths; existing files are refused. Ctrl+C closes capture.
Input is raw newline-delimited firmware TEL frames, not the Python simulation
CSV. Unsupported debug lines/bad CRCs are rejected. A partial trailing frame
is ignored. Overlong lines are discarded through the next newline.

## Exact firmware protocol

Legacy TEL v1 source: nguyenminhquan7826/STM32_IMU, commit
08516ddd29cdf0eb7c58e1a0f4e4339ed39f4f66, Bosch_update/Core/Src/communication.c.
USART2 115200 baud, 8 data bits, no parity, 1 stop bit, no flow control.

```
TEL,1,packet_seq,tx_ms,enc_seq,enc_ms,enc_total,enc_delta,speed_mps,steering_cmd_deg,pwm_cmd,imu_seq,imu_ms,lin_ax,lin_ay,gyro_z_dps,yaw_deg,calib,flags,crc16\r\n
```

TEL v1 has exactly 20 fields. The diagnostic firmware below defaults to TEL v2; the receiver supports both. Calibration is hexadecimal; flags are decimal. CRC is four
hex digits: CCITT-FALSE, init FFFF, polynomial 1021, covering TEL through flags
for v1, or through imu_system_error for v2 (exclude comma preceding CRC and CR/LF). Fields are range/finite-validated.
CRC-valid is not the same as a usable sensor sample.

Flags bits 0 and 1 must both be set. Embedded timestamp ages must be <=100 ms;
encoder/IMU timestamp skew <=50 ms. Sensor calibration bits are logged but not
used to assert physical calibration or gate integration yet. No host/STM32
clock synchronization is implied: source freshness checks cannot detect an
entire replayed/delayed serial stream. This is not an actuator safety layer.

## Odometry definition and assumptions

- Initial pose is supplied by user in a known map frame. First accepted IMU yaw
  becomes the local heading reference; absolute compass yaw is not map yaw.
- Default yaw convention matches laas-bfmc step12-status-sync: BNO heading
  increases clockwise, mathematical yaw increases counterclockwise. Use
  --imu-ccw only after verifying the sensor mounting/convention.
- Gyro Z can have a different convention from BNO heading. `--gyro-sign 1`
  converts raw gyro deg/s to rad/s without negation; `--gyro-sign -1` negates it.
  The override is independent of heading and command-line option order. If
  omitted, gyro retains the legacy conversion linked to `--imu-ccw`.
  The rotation_03 recording shows opposing yaw/gyro directions with the legacy
  conversion; use `--gyro-sign 1` with default heading for that mounting as an
  offline candidate. Confirm a physical left turn gives positive yaw change
  AND positive r before using this convention for control or sensor fusion.
  Calibration and physical mounting still require verification.
- Physical yaw is unwrapped continuously for later Actor feature parity.
- Travel = difference of cumulative signed enc_total * metres_per_count.
  encoder delta belongs only to the latest 10 ms sample and is deliberately NOT
  accumulated across 20 ms telemetry packets. Intermediate packet loss is
  recovered via cumulative counts; no distance since STM32 boot is applied to
  user initial pose.
- metres_per_count = 2*pi*.0325/(11*4*19*(38/13)) = 0.0000835635165 m.
- X/Y integrate travel with circular midpoint heading. No-slip assumption;
  no lateral velocity estimate, Kalman filter, wheel-slip/radius compensation,
  or absolute-position correction is included. vx output is STM32 speed, not
  an independent measured ground speed.
- Duplicate/reordered packets or repeated encoder samples do not add distance.
  uint32 timestamp/sequence rollover and int32 total-count rollover are handled.
- Gaps >200 ms, encoder/IMU reset/reordering, or inferred speed >0.8 m/s latch
  an odometry fault. Pose freezes until process restart with a known initial
  pose. Never silently rebase the pose after an unknown-distance gap/reset.
  Invalid flags/stale/skew samples are rejected; later data may bridge only if
  within the same gap/speed checks.

CSV: acceptance/status, source times, estimated X/Y/yaw, measured vx/yaw-rate,
signed integrated travel, cumulative ticks, flags and calibration. Rejected
samples carry the LAST estimate, not a newly valid pose; always use accepted.
No global ground-truth CTE can be inferred from this log alone.

## Validation performed

Compiled with g++ C++14 -O2 -Wall -Wextra -Wpedantic -Werror on the host.
C++ tests cover known CRC vector 123456789->29B1, valid/invalid packets, numeric
range/nonfinite rejection, stale flags, duplicates, signed count recovery,
yaw wrap, timestamp/sequence/count rollover and latched gap faults.
PTY integration verifies fragmented serial frames, raw capture, corrupt and
oversized lines, packet loss, replay, and absence of transmitted commands.
No physical Pi/STM32 test or on-device timing claim has been made. The provided
CMake file is optional; the host checks used direct g++ compilation.


## Native Fixed NMPC: offline Python/C++ parity

The C++14 library independently constructs the bicycle model, RK4 integrator,
multiple-shooting objective and constraints using CasADi C++. It does not load
a Python-exported solver. State order is `vx,vy,psi,r,X,Y`; input is
`acceleration_mps2,wheel_steering_rad`. R penalizes input **increments**.
Predicted states 1 through N-1 use Q; state N uses Qf. Heading error is wrapped.
The output acceleration is not a motor speed setpoint; there is no actuator
adapter in this milestone.

Host prerequisites: Linux, g++, Python with NumPy and **CasADi 3.7.2**.
From the repository root:

```bash
python3 deployment_cpp14/tools/build_fixed_nmpc.py
python3 deployment_cpp14/tests/test_fixed_nmpc.py
```

The helper links the Linux CasADi Python wheel's C++ headers/libraries with
`_GLIBCXX_USE_CXX11_ABI=0`, matching that wheel's GNU CMake configuration.
Python is only used to build and verify on the host; the executable itself
uses native CasADi shared libraries, including SQP/QRQP plugins. Keep the wheel
library directory available (the helper sets its rpath). This helper is not a
cross-compiler and does not produce a Pi binary on an x86 workstation.

For a native Pi build, install **aarch64 CasADi 3.7.2 C++ libraries/headers**
with SQP/QRQP and an ABI compatible with your compiler, then enable the target:

```bash
cmake -S deployment_cpp14 -B deployment_cpp14/build-native -DBUILD_FIXED_NMPC=ON -DCMAKE_BUILD_TYPE=Release -Dcasadi_DIR=/path/to/casadi/cmake
cmake --build deployment_cpp14/build-native -j2
ctest --test-dir deployment_cpp14/build-native --output-on-failure
FIXED_NMPC_PROBE="$PWD/deployment_cpp14/build-native/fixed_nmpc_probe" python3 deployment_cpp14/tests/test_fixed_nmpc.py
```

CMake gets ABI settings from `casadi::casadi`. The parity suites run as separate
Python commands; CTest registers telemetry and online-lifecycle contract tests. Leaving
`BUILD_FIXED_NMPC=OFF` preserves the CasADi-free receiver build.

`fixed_nmpc_probe input.txt output.txt` accepts a versioned numeric fixture.
`tests/test_fixed_nmpc.py::fixture` and `write_input` define the complete input:
`FIXED_NMPC_V1`, then lines `key count values...`. All physical values use SI
units. References are N+1 consecutive six-vectors; guesses contain N consecutive
six-state vectors followed by N two-input vectors. State bounds may be infinite;
states, references, inputs and model parameters must be finite. Weights must
be positive. The configured beta and lateral-speed limits are required.
Output uses `FIXED_NMPC_RESULT_V1` and the same key/count format. Dense Jacobians
are flattened column-major. Configuration is validated before constructing the
solver or opening the output file.

Exit status is 0 for a successful solve with finite objective and maximum
constraint/variable violation <=1e-6; 2 for a failed/infeasible solve; 1 for an
invalid file/configuration or I/O error. `control` and `shifted` are empty on
solve failure: never treat a failed solution as a newly valid command. Output
may contain a failed candidate `solution` for diagnostics only. This is a
numerical test tool, not a real-time controller or hardware failure policy.

Verification covers legacy parameters (.2515 m wheelbase, +/- .55 rad) and
hardware parameters (.250 m, +/-22.835397 degrees), always using identical
settings in Python and C++. It compares RK4, packed parameters, cost, objective
gradient, constraints, dense Jacobian, solved trajectory, first command and
shifted warm start, including +/-pi heading and N=1. A 20-step receding-horizon
case exercises straight/curved references and reused warm starts. Negative
tests reject malformed/nonfinite states, invalid horizon/Ts/weights and ensure
an infeasible problem produces no new control. These are parity checks, not
proof of stability, sensor estimation accuracy or Pi deadline performance.

Solver diagnostics: `solver_status_code` is 0 accepted, 1 CasADi reported
failure, 2 constraint violation above tolerance despite solver success,
3 nonfinite objective, or 4 solver exception. Failed runs also print the
CasADi return status/exception to stderr.


## Four modes with native online adaptation

The standard-library `online_ac` library implements the same 17-64-64 tanh
Actor, eight Gaussian mean/sigma heads, squashed physical Q/R weights, analytic
score-function backpropagation, output-specific factors, optional mu penalty
and plain SGD as the Python evaluation code. The Critic is **six direct P
coefficients**, not another neural network. Qf = diag(P); it updates by
projected TD(0), with semi-gradient or sampled residual-gradient selected by
configuration. No offline training driver is ported.

| Mode | Q/R used | P/Qf used | Online update |
| --- | --- | --- | --- |
| fixed | exported fixed_q/fixed_r | separate fixed_qf | none |
| actor_adapt | sampled Actor output | exported initial P held fixed | Actor only |
| critic_adapt | deterministic Actor mean output | live P | Critic only |
| full_adapt | sampled Actor output | live P | Actor and Critic |

All runs receive independent copies of the same exported model. `initial_heads`
retains learned W1/b1/W2/b2, resets both output heads to nominal Q/R and sigma,
and resets P to initial_P. Thus the **nominal** starting weights match Fixed
when fixed_Qf = initial_P; sampled Actor weights can differ from the first step.
`trained` retains all learned parameters and P; its starting weights need not
match Fixed. Export refuses trained Q/R bound changes that would remap learned
physical outputs.

Host export (NPZ is read without pickle):

```bash
python3 deployment_cpp14/tools/export_online_model.py --checkpoint nmpc_casadi/results_v11_best/checkpoint_best_frozen.npz --output /tmp/controller.model --start initial_heads --horizon 20
```

Add `--config path/to/evaluation_config.json` to use a saved experiment's
`checkpoint_config`, or a plain configuration JSON. The exporter does **not**
import the evaluation driver or silently apply its editable LR/bound overrides.
Without --config it uses checkpoint metadata. Change weights/bounds/LR in that
explicit JSON, not inside the C++ source. `train_length_m` must be present.
The .model.json sidecar records SHA256 provenance, selected start/schedule and
source/effective settings. Never overwrite the source checkpoint. Numeric
models use `AC_MODEL_V1`, row-major tensors, and finite validated fields.
C++ runtime needs neither Python nor NPZ support.

Native integration API:

- `OnlineController::propose(features[, epsilon])` supplies Q/R and current P.
- Supply these to a persistent `FixedNmpc(config, true)` via `set_step`, then
  solve. Dynamic weight parameters avoid rebuilding the NLP for every step.
- After applying a successful command and receiving the next state,
  `observe(error, next_error, reward, terminated, truncated)` performs learning.
  Reward is supplied by the environment; task Qe/Re remain separate from Q/R.
- `cancel()` discards an unapplied proposal after a solver failure. An invalid
  feedback/candidate update leaves model, pending buffers and counters intact.
- Fixed feature scales match Python, including previous steering divided by
  .55 even with a smaller hardware steering limit. Only heading **error** is
  wrapped; physical heading must be continuous. Feature metadata carries
  reference origin/initial heading, path progress, current/preview curvature
  and the exported train length.

For horizon=1, Actor uses the same pre-update TD as Critic on every transition.
For horizon=20/full_horizon, hold Actor fixed while collecting **39 transitions**;
then use 20 full 20-step targets and one mean batch gradient. The last 19
transitions supply context only and are discarded after the update, exactly
as in Python. Critic still updates every transition. All Actor targets in that
block use its starting P snapshot. A true terminal event allows shorter
returns; a truncation retains bootstrap and excludes insufficient horizons.
`rollout_block` is also supported: collect horizon transitions, then use returns
of decreasing lengths and one mean gradient. Neither design sums the batch
loss into an implicit increase of LR.

Seeded native sampling uses mt19937_64 and std::normal_distribution. It is
repeatable on the same C++/standard-library implementation, but is **not**
NumPy's PCG64 stream and is not promised bitwise across library versions.
Supply explicit eight-dimensional epsilons to compare languages. The offline
runner logs the actual epsilon, mu, sigma, latent, Q/R/P, TD and update sizes.
Final `.model` files contain parameters only: they omit RNG and pending rollout
buffers, so they are warm starts, not exact continuation checkpoints.

### Run a no-hardware trial

On Linux/WSL with the host dependencies above plus matplotlib:

```bash
python3 deployment_cpp14/tools/build_fixed_nmpc.py
python3 deployment_cpp14/tools/run_offline_trial.py --checkpoint nmpc_casadi/results_v11_best/checkpoint_best_frozen.npz --output native_trial_01 --steps 80 --seed 0 --horizon 20
```

Use a new output directory. Optionally pass --config as for export. This runs
all four native C++ controllers with a short synthetic reference, native RK4
plant and hardware geometry/limits; Python prepares the reference and plots.
It writes trajectories.png, summary.csv, per-mode CSV/numeric diagnostics and
final models. CTE is geometric distance from the simulated position to the
provided polyline; task Qe/Re are illustrative fixed smoke-test settings.
This trial validates execution, not superiority on your real test route.

For custom numerical fixtures:
`four_mode_probe model scenario output mode [seed]` reads AC_MODEL_V1 and
AC_ROLLOUT_INPUT_V1; `run_offline_trial.py::prepare_case` defines the scenario.
`reference_sequence` has steps+N+1 time-indexed states; feature metadata has one
nine-vector per step. Optional `epsilon` contains steps*8 values; absent means
native seeded sampling. Exit 2 and complete=0 mark an aborted solve; no learning
or plant propagation occurs for the failed action. Partial logs remain usable.
Reference projection/resampling from the real CAD route and sensor-driven
feedback are not part of this synthetic harness.

Run the parity suites after building:

```bash
python3 -m unittest discover -s deployment_cpp14/tests -p 'test_online*.py' -v
python3 deployment_cpp14/tests/test_four_mode_rollout.py
python3 deployment_cpp14/tests/test_fixed_nmpc.py
deployment_cpp14/build/test_online_contract
```

For CMake-built executables set ACTOR_CRITIC_PROBE, ONLINE_CONTROLLER_PROBE,
FOUR_MODE_PROBE and FIXED_NMPC_PROBE to their respective absolute paths before
running Python tests. The contract test uses assertions even in Release.
No Pi deadline, real sensor state observer, actuator mapping, UART control or
real-vehicle validation is claimed by these tests.

## Real CSV route: full Python/C++ comparison

Build from the repository root; `reference_probe` and `route_controller` are now
included in `build/`:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
python3 deployment_cpp14/tests/test_reference_path.py
python3 deployment_cpp14/tests/test_route_controller.py
```

Run both languages on your actual evaluation CSV and checkpoint:

```bash
python3 deployment_cpp14/tools/compare_route.py --checkpoint nmpc_casadi/results_v11_best/checkpoint_best_frozen.npz --config nmpc_casadi/evaluation_four_modes_5/evaluation_config.json --reference nmpc_casadi/test_reference/test_xref.csv --output route_comparison_01 --max-steps 2500 --horizon 20 --seed 0
```

Replace checkpoint/config paths with your files. Omit --config to use checkpoint
metadata as exported; it does not silently apply editable Python evaluation
settings. The comparison uses the existing Python TrainEnvironment,
adaptive_rollout and frozen_rollout, without editing those modules. C++ reads
the **original CSV independently**; Python-generated horizons are never fed to
it. The run checks that source reference bytes stay unchanged during evaluation.

Native route handling implements the ten-column CAD validation, heading unwrap,
0.20 m horizon-only tail, local segment search (0.15 m back, 1.2 m ahead),
monotonic progress, interpolation, midpoint horizon and geometric CTE. The
runtime uses legacy Python geometry/constraints (.2515 m, +/- .55 rad) for this
comparison, not an implicit switch to the calibrated hardware limits.

The initial normal/heading offsets, feedforward RK4 guess, rate-limited fresh
retry guess, two SQP attempts, held previous control after both fail, three-fail
termination and final .03 m progress margin match the Python simulation. A
failed retry does not overwrite the warm start. **This hold-and-learn fallback
belongs to simulation parity, not an implemented hardware failure policy.**
It differs intentionally from the earlier short synthetic probe's abort policy.
Fixed preserves simultaneous completion/failure flags if the third held step
crosses the goal threshold. Adaptive mode rejects that combination as the
original Python compute_training_reward helper does. Native exit codes are
0 reached, 2 failure-terminal (takes priority over reached), 3 truncated, and
1 invalid input/I/O/runtime error; inspect the saved flags too.

One saved epsilon tape is used by both languages, shared by control-step index
across modes. Task Qe/Re and optional learning-only failure penalties come from
the explicit exported configuration. --feature-scale route (default) matches
what the existing evaluator actually passes as train_length_m: the current
map length. --feature-scale train uses the checkpoint's training length in BOTH
languages; this changes the experiment and is recorded, not silently selected.

Outputs:

- trajectories.png, cte_mean_max.png, full_adapt_weights.png: native results.
- python_cpp_overlay.png: both languages plotted together for each mode.
- MODE_python.csv and MODE_cpp.csv: per-step states, weights, CTE, rewards,
  solver status, features and updates; the final post-action point is retained.
- MODE_cpp.csv.model and .summary: final native parameters and metrics.
- initial.model + provenance JSON, epsilon.npy, settings.txt, manifest.json:
  shared model/settings and checkpoint/reference/config/binary SHA256 hashes.
- parity.json: per-field errors, final tensor comparisons, status/count checks.
- MODE_solver_replays/: failed Python NLP inputs, native replays and diagnostic
  evaluations, when the sibling fixed_nmpc_probe executable is available. The
  native probe accepts dynamic_weights=1 for these exact solver requests.

Default tolerances are atol=1e-7, rtol=1e-6 and are saved in parity.json. A
comparison exits **4** if any strict parity check differs; this preserves all
results and plots, rather than treating the run as a successful match.
`trajectory_pass` excludes only differences in primary/retry selection;
`pass` still checks those discrete diagnostics. End-of-run failure/truncation,
step count and applied controls remain part of trajectory checks. A stopped
run is marked incomplete on plots and cannot be compared as a completed lap.

On the recorded three-seed test, Fixed/Critic/Full match in all seeds and Actor
matches fully in seed 1. Actor seed 2 matches trajectory/weights but retry
selection differs; Actor seed 0 fails in both languages at slightly different
steps. Saved failed-input replays match numerically and in failure status.
Do not claim all four modes have unconditional full-route parity or stable
learning based only on the small fixture tests. See the detailed verification
record in docs/superpowers/plans/2026-11-10-route-cpp-verification.md.

Gaussian sensor noise, STM32 emulation and hardware actuation are subsequent
milestones; this comparison uses clean simulated state feedback.

### Replay with independent gyro convention

```bash
./build/telemetry_rx --input rotation_03.log --output rotation_03_corrected.csv --gyro-sign 1
```

Use the original TEL log for a faithful replay. A CSV lacks some raw TEL fields;
a reconstructed TEL stream is only a synthetic diagnostic. Existing CSV gyro can
be negated for offline comparison, but that does not recreate missing wire data.
No Kalman filter, automatic sign inference, or actuator command is added here.

## Experimental optional yaw/bias Kalman

The existing independent `--gyro-sign 1` mapping remains explicit; defaults are
unchanged. Enable the **diagnostic** filter on replay or RX-only serial capture:

```bash
cmake -S . -B build -DBUILD_FIXED_NMPC=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --target telemetry_rx test_telemetry test_yaw_kalman -j2
ctest --test-dir build --output-on-failure
./build/telemetry_rx --input rotation_03.log --output filtered.csv \
  --gyro-sign 1 --yaw-kalman \
  --kf-heading-sigma-deg 1 --kf-gyro-sigma-dps 0.35 --kf-bias-rw-dps 0.01
```

With `--yaw-kalman`, CSV appends `kf_status,yaw_kf_rad,gyro_bias_kf_radps,
r_bias_corrected_radps`. Existing measured yaw, rate, X/Y and all previous CSV
columns remain unchanged. Filtered yaw is continuous in radians; bias and
corrected rate are rad/s. Corrected rate subtracts estimated bias and is **not**
a separately smoothed gyro signal. Without the flag the original CSV schema is
unchanged. NMPC/odometry do not automatically consume the experimental output.

The filter uses state [yaw,bias], gyro input, heading observation, wrapped
innovation and Joseph covariance. `dt` comes from IMU timestamps. Initial
standard deviations are 1 degree yaw and 1 degree/s bias. Noise options above
are trial assumptions: heading standard deviation (degrees), sampled gyro
standard deviation (degrees/s), and bias random-walk density
(degrees/s/sqrt(second)). All must be finite in (0,1000]. No calibration-based
noise model or magnetic-jump rejection is implemented. BNO NDOF heading already
uses gyro; the prototype does **not** model that correlation, so its covariance
is not a calibrated uncertainty bound and improvement on hardware is unproven.

Only accepted odometry samples with new IMU time/sequence update the filter.
Duplicate IMU samples or rejected odometry samples have blank KF numeric fields
and an explicit status. An IMU gap above 200 ms latches a filter restart-required
status and returns exit code 2, without changing odometry's separate fault policy. Heading-only missing
updates are supported by the filter core for tests; the current TEL receiver
requires the normal valid/fresh sensor flags before any filter update.

### Relative heading/gyro timing audit (host only)

```bash
# Old rotation_03.csv used the legacy negative gyro conversion:
python3 deployment_cpp14/tools/audit_imu_timing.py rotation_03.csv \
  --gyro-multiplier -1 --output timing_audit.json
# For a CSV captured using --gyro-sign 1 use --gyro-multiplier 1 instead.
python3 deployment_cpp14/tests/test_imu_timing.py
```

This analysis requires numpy only on the analysis host, not on Pi receiver
runtime. It compares 100 ms averaged rates over rotating samples, scans relative
shifts on a 5 ms grid within +/-250 ms, and reports zero-lag and best-lag errors
plus an exploratory amplitude gain. Subsample interpolation is not evidence of
5 ms physical timing accuracy. It never changes live data or applies a gain.
See `docs/sensor_kalman_validation.md` for current findings and limits.

### Labelled turn evaluation (standard-library Python)

`audit_turns.py` measures heading change, trapezoid gyro integral and a separately
bias-corrected gyro integral between supplied time boundaries. It retains
unwrapped yaw and interpolates at window endpoints. References are **signed
independent angles**, not heading-derived labels. For example a physically
verified 90-degree left turn has reference_deg=90; right return -90. Leave null
if unknown: the report will not invent reference errors. Replace all example
times in `examples/turn_windows.json` with actual observed turn boundaries
(seconds since first IMU timestamp).

```bash
python3 deployment_cpp14/tools/audit_turns.py rotation_03.csv \
  --windows my_turn_windows.json --gyro-multiplier -1 --bias-dps 0 \
  --output turn_audit.json
python3 deployment_cpp14/tests/test_turn_audit.py
```

For new CSV captured with `--gyro-sign 1`, use `--gyro-multiplier 1`; old legacy
rotation_03 uses -1. Do not invert twice. Bias is an explicitly supplied deg/s
value from a separate stationary check, not a value fitted to the turn itself.
With unknown bias keep 0 and report the uncompensated result. Gain ratios from
near-zero net turns are uninformative and not a calibrated scale factor.
Input must be an accepted-only continuous segment with new IMU timestamps and
gaps <=200ms; split invalid sections rather than silently integrating them.
Host timestamps are absent, so this cannot certify STM32 clock accuracy.

STM32 configuration readback is prepared separately in firmware repository
`STM32_IMU`, branch `sensor-config-diagnostics`; TEL v1 remains unchanged.
See that branch's `SENSOR_CONFIG_READBACK.md` before flashing.

## Host/STM32 clock-rate trial (120 seconds)

Record source timestamps AND host read timestamps without changing STM32
firmware. Keep the vehicle stationary and motor power disconnected. After
startup-discard completion let capture finish normally; don't suspend/debug
STM32, replay old data or run another serial reader during the trial.

```bash
cmake -S . -B build -DBUILD_FIXED_NMPC=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --target telemetry_rx test_telemetry test_yaw_kalman -j2
./build/telemetry_rx --device /dev/ttyACM0 --duration 120 \
  --startup-discard-ms 1000 --gyro-sign 1 --host-timestamps \
  --raw-log clock_trial_01.log --output clock_trial_01.csv
python3 deployment_cpp14/tools/audit_clock_rate.py clock_trial_01.csv \
  --output clock_trial_01_report.json
```

Use a new filename on repeats (02,03); receiver refuses overwrites. Send CSV,
original TEL log, JSON and the final terminal counters for analysis. The new
CSV is essential: older CSV/TEL cannot reconstruct original host receive times.

`--host-timestamps` is opt-in and serial-only (`--device`); `--input` rejects
it. With it CSV appends:

- `host_rx_monotonic_ns`: integer `std::chrono::steady_clock` nanoseconds sampled
  immediately after OS `read()` returns, before file logging/CRC parsing.
  On Linux this is a monotonic clock, not UTC and not comparable across boots.
- `host_rx_elapsed_s`: relative to the first CRC-valid retained frame's read.
- `host_rx_batch_id`: one identifier per successful OS read. Multiple complete
  frames from one read share a timestamp/ID. A fragmented frame uses the read
  that completes its newline. IDs can start above 1 due to startup discard.

Raw TEL log bytes remain unchanged. The default CSV schema is unchanged without
this flag, including when Kalman is disabled. Receive timestamps measure a host
read event, NOT the hardware sampling, UART first-byte or end-to-end latency.

The standard-library Python audit uses accepted rows, validates monotonic host
and forward/rollover source time, keeps the latest source packet per read time,
drops the first 5 host seconds, and forms 5-second median bins. A median pairwise
slope (at most 200 bins) estimates source seconds per host second, with OLS and
half-recording comparisons for diagnostics. At least 60 seconds and 8 populated
bins are required; 120 seconds is recommended. Source epoch and host epoch are
irrelevant; subtract integer nanoseconds before converting to seconds.

A ratio of 1.02 means source time advances about 2% faster than host receive
time in that recording. It is an **apparent clock rate**, not yet oscillator
calibration: changing USB backlog/scheduler delay can mimic drift, and the host
clock itself is not a certified standard. Inspect warnings/residuals and repeat
before concluding a time-scale error. No gain, sensor unit, gyro integration
time, firmware or live clock is automatically corrected by this feature.

Host regression checks:

```bash
python3 deployment_cpp14/tests/test_clock_audit.py
python3 deployment_cpp14/tests/test_rx_host_time.py ./build/telemetry_rx
```

### Offline time-scale sensitivity for recorded turns

`audit_turns.py --source-clock-ratio R` accepts an explicitly supplied trial
ratio (STM32 seconds per host second), default 1. Window boundaries and the
legacy duration_s stay in original SOURCE seconds. It retains raw
`gyro_integral_deg` and adds `gyro_time_corrected_integral_deg` and
`time_corrected_duration_s`. Heading and gyro amplitude do not change. The
bias-corrected angle, if bias is supplied, subtracts bias over corrected time.
Reference-angle errors remain null unless an independent angle is supplied.

This is an offline sensitivity check, not a live clock/PID/NMPC correction.
A ratio from one host-clock recording is not assumed calibrated for all runs.
See `docs/sensor_reports/turn_90_02/time_scale_trial.md` for the trial using
1.020673210227752 measured in clock_trial_01 and the remaining disagreement.


## Sensor pipeline diagnostics (TEL v2)

Update/build the Pi receiver **before flashing the new STM32 diagnostic firmware**.
The receiver accepts TEL1 (20 fields) and TEL2 (29 fields). Default CSV/odometry
columns remain available; use `--diagnostics` to retain sensor-reported values
and v2 metadata. An old receiver cannot decode TEL2. Firmware can be rebuilt
with TELEMETRY_PROTOCOL_VERSION=1 to retain its legacy v1/50Hz output.

TEL2 keeps v1 fields through flags, then appends before CRC:

```
gyro_x_dps,gyro_y_dps,roll_deg,pitch_deg,imu_read_start_ms,imu_read_end_ms,enc_interval_ms,imu_system_status,imu_system_error
```

TEL2 sends at nominal 25Hz to retain UART bandwidth headroom; IMU/encoder tasks
remain nominal 100Hz and motor/servo nominal 50Hz. These are diagnostic logs,
not every 100Hz IMU sample. Heading/roll/pitch use 4 decimal places, retaining
1/16-degree resolution. The parser enforces read_end==imu_ms and forward/wrapped
read timing. A v1 frame has empty v2-only diagnostic CSV fields.

`--diagnostics` appends raw sensor-reported degrees/deg/s (not normalized or
unscaled register words), sequence IDs, encoder delta/interval, commands, linear
acceleration and system status/error. Heading and gyro XYZ still use the sensor's
axes; do not treat them as a full vehicle-frame attitude transform. No new
Kalman settings, source clock scaling or calibration gate is applied.
`imu_read_start/end` bound the I2C sensor/status read, not internal physical
sample times. Host receive timestamps remain distinct OS read events.

Capture stationary, then slow flat turns; keep motor power disconnected for
initial verification and let STM32 run without debug suspensions:

```bash
./build/telemetry_rx --device /dev/ttyACM0 --duration 90 \
  --startup-discard-ms 1000 --gyro-sign 1 --host-timestamps --diagnostics \
  --raw-log pipeline_01.log --output pipeline_01.csv
python3 deployment_cpp14/tools/audit_sensor_pipeline.py pipeline_01.log pipeline_01.csv \
  --gyro-sign 1 --output pipeline_01_audit.json
```

The independent standard-library audit checks original TEL CRC, field mapping,
integer/float preservation, sign/degree conversion and accepted-pose midpoint
integration, and retains mismatch examples. It flags invalid/incomplete lines.
It does not prove physical angle accuracy or the receiver's acceptance policy;
read hardware I2C/UART counters separately. It assumes default wheel geometry;
provide matching x0/y0/yaw0 and heading/gyro signs if receiver options differ.
No angle or clock is silently fitted. Sensor bias, magnetic interference,
calibration and tilt can only be assessed against appropriate physical evidence.

Firmware changes remove PWM startup on encoder TIM3, check encoder HAL startup,
and calculate encoder velocity and PID dt from measured **STM32** intervals.
This handles scheduler jitter; it does not calibrate the source ms clock. Check
`g_encoder_task_status` and manually turn the wheel before any powered PID test.
Full firmware build and motor/PID bench validation remain required in CubeIDE.
