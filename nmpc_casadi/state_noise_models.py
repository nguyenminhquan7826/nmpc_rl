"""Measurement-noise library for the six measured vehicle states.

Extends the iid Gaussian model in gaussian_state_sensor.py with other common
sensor-error models. The noise acts only on the MEASURED state used by NMPC,
the Actor and the Critic; the plant always evolves from the true state.

State order: [vx m/s, vy m/s, psi rad, r rad/s, X m, Y m].

Each model is parameterized relative to a base standard deviation vector
``sigma = scale * BASE_STD`` so that the levels are comparable. All levels
are illustrative, not calibrated sensor specifications.

Reproducibility: random draws at control step k depend only on
(seed, model id, k), so all four controller modes see the same disturbance
sequence at the same time index. Recursive models (random walk,
Gauss-Markov) are computed from these per-step innovations and cached, so
they are also pure functions of k. Models that depend on past measurements
(delay, dropout) keep a history that is reset whenever step 0 is requested,
i.e. on every environment reset.

Public interface (same as GaussianStateSensor):
    measure(true_state, step) -> (measured_state, measured_state - true_state)
"""
from __future__ import annotations

import numpy as np

STATE_NAMES = ("vx", "vy", "psi", "r", "X", "Y")
# Same as the default documented in SENSOR_NOISE_EVALUATION.md.
BASE_STD = (0.005, 0.005, float(np.deg2rad(0.5)), 0.01, 0.005, 0.005)
DEFAULT_DT = 0.071  # baseline.Ts; kept local to avoid importing CasADi models

NOISE_TYPES = (
    "gaussian",      # white Gaussian
    "uniform",       # white uniform, same variance
    "laplace",       # white Laplace, same variance, heavier tails
    "student_t",     # white Student-t (nu=3), occasional large errors
    "impulse",       # Gaussian + sparse spikes/outliers (GPS multipath)
    "bias",          # constant offset + Gaussian
    "random_walk",   # drifting bias (Brownian) + Gaussian
    "gauss_markov",  # colored first-order (AR(1)) noise
    "sinusoidal",    # periodic vibration + Gaussian
    "quantization",  # finite sensor resolution
    "delay",         # measurement latency + Gaussian
    "dropout",       # packet loss: hold last measurement + Gaussian
    "scale_factor",  # multiplicative velocity/yaw-rate gain error + Gaussian
    "combined",      # bias drift + colored + spikes + quantization + delay
)

# Default model parameters. Amplitudes are multiples of sigma.
DEFAULT_PARAMS = {
    "student_t": {"nu": 3.0},
    "impulse": {"probability": 0.02, "amplitude_sigma": 10.0},
    "bias": {"amplitude_sigma": 2.0},
    "random_walk": {"step_sigma": 0.05},
    "gauss_markov": {"tau_s": 1.0},
    "sinusoidal": {"frequency_hz": 2.0, "amplitude_sigma": 1.414213562373095,
                   "white_sigma": 0.3},
    "quantization": {"resolution_sigma": 3.4641016151377544},  # sqrt(12)
    "delay": {"steps": 3},
    "dropout": {"probability": 0.10},
    "scale_factor": {"gain_std": 0.03},
    "combined": {"white_sigma": 0.5, "rw_step_sigma": 0.03, "gm_sigma": 0.7,
                 "tau_s": 1.0, "spike_probability": 0.01,
                 "spike_amplitude_sigma": 8.0, "resolution_sigma": 1.0,
                 "delay_steps": 2},
}

# Velocity-type states affected by scale-factor error: vx, vy, r.
_SCALE_MASK = np.array([1, 1, 0, 1, 0, 0], dtype=float)


def _check_step(step):
    if isinstance(step, (bool, np.bool_)) or not isinstance(step, (int, np.integer)) or step < 0:
        raise ValueError("Control step must be a nonnegative integer")
    return int(step)


class StateNoiseSensor:
    """Six-state measurement model with selectable noise type."""

    def __init__(self, noise_type="gaussian", seed=0, scale=1.0,
                 base_std=BASE_STD, dt=DEFAULT_DT, **params):
        if noise_type not in NOISE_TYPES:
            raise ValueError(f"Unknown noise_type {noise_type!r}; choose from {NOISE_TYPES}")
        if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("Sensor seed must be a nonnegative integer")
        base = np.asarray(base_std, dtype=float)
        if base.shape != (6,) or not np.isfinite(base).all() or np.any(base < 0):
            raise ValueError("base_std must be six finite nonnegative numbers")
        if not np.isfinite(scale) or scale < 0:
            raise ValueError("scale must be finite and nonnegative")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive")
        self.noise_type = noise_type
        self.seed = int(seed)
        self.scale = float(scale)
        self.sigma = float(scale) * base
        self.dt = float(dt)
        cfg = dict(DEFAULT_PARAMS.get(noise_type, {}))
        unknown = set(params) - set(cfg)
        if unknown:
            raise ValueError(f"Unknown parameters for {noise_type}: {sorted(unknown)}")
        cfg.update(params)
        self.params = cfg
        self._type_id = NOISE_TYPES.index(noise_type)
        # Per-run caches/history, cleared at step 0.
        self._rw = [np.zeros(6)]   # random-walk state by step
        self._gm = []              # Gauss-Markov state by step
        self._truth = []           # true states by step (delay)
        self._measured = []        # measurements by step (dropout)

    # ----- deterministic random streams -------------------------------------
    def _rng(self, step, stream):
        return np.random.default_rng(
            np.random.SeedSequence([self.seed, self._type_id, int(stream), int(step)]))

    def _static_rng(self, stream):
        """Draws fixed for the whole run (bias sign, phase, gain error)."""
        return np.random.default_rng(
            np.random.SeedSequence([self.seed, self._type_id, int(stream), 2**31 - 1]))

    def _white(self, step, factor=1.0, stream=0):
        return factor * self.sigma * self._rng(step, stream).normal(size=6)

    def _random_walk(self, step, step_sigma, stream=1):
        while len(self._rw) <= step:
            k = len(self._rw)
            self._rw.append(self._rw[-1] + step_sigma * self.sigma
                            * self._rng(k, stream).normal(size=6))
        return self._rw[step]

    def _gauss_markov(self, step, tau_s, factor=1.0, stream=2):
        phi = float(np.exp(-self.dt / tau_s))
        while len(self._gm) <= step:
            k = len(self._gm)
            w = self._rng(k, stream).normal(size=6)
            if k == 0:  # start in stationary distribution
                self._gm.append(factor * self.sigma * w)
            else:
                self._gm.append(phi * self._gm[-1]
                                + np.sqrt(1 - phi**2) * factor * self.sigma * w)
        return self._gm[step]

    def _spikes(self, step, probability, amplitude_sigma, stream=3):
        rng = self._rng(step, stream)
        hit = rng.random(6) < probability
        sign = np.where(rng.random(6) < 0.5, -1.0, 1.0)
        return hit * sign * amplitude_sigma * self.sigma

    def _quantize(self, values, resolution_sigma):
        delta = resolution_sigma * self.sigma
        out = values.copy()
        nz = delta > 0
        out[nz] = np.round(values[nz] / delta[nz]) * delta[nz]
        return out

    # ----- public API -------------------------------------------------------
    def reset(self):
        self._rw = [np.zeros(6)]
        self._gm = []
        self._truth = []
        self._measured = []

    def measure(self, true_state, step):
        step = _check_step(step)
        truth = np.asarray(true_state, dtype=float)
        if truth.shape != (6,) or not np.isfinite(truth).all():
            raise ValueError("true_state must be six finite numbers")
        if step == 0:
            self.reset()
        # History must be filled sequentially for delay/dropout.
        if step != len(self._truth):
            raise ValueError("measure() must be called with consecutive steps starting at 0")
        self._truth.append(truth.copy())
        measured = self._model(truth, step)
        self._measured.append(measured.copy())
        return measured, measured - truth

    def _model(self, x, k):
        t, p, s = self.noise_type, self.params, self.sigma
        if t == "gaussian":
            return x + self._white(k)
        if t == "uniform":
            return x + np.sqrt(3.0) * s * self._rng(k, 0).uniform(-1, 1, size=6)
        if t == "laplace":
            return x + (s / np.sqrt(2.0)) * self._rng(k, 0).laplace(size=6)
        if t == "student_t":
            nu = float(p["nu"])
            return x + s * np.sqrt((nu - 2) / nu) * self._rng(k, 0).standard_t(nu, size=6)
        if t == "impulse":
            return x + self._white(k) + self._spikes(k, p["probability"], p["amplitude_sigma"])
        if t == "bias":
            sign = np.where(self._static_rng(10).random(6) < 0.5, -1.0, 1.0)
            return x + sign * p["amplitude_sigma"] * s + self._white(k)
        if t == "random_walk":
            return x + self._random_walk(k, p["step_sigma"]) + self._white(k)
        if t == "gauss_markov":
            return x + self._gauss_markov(k, p["tau_s"])
        if t == "sinusoidal":
            phase = 2 * np.pi * self._static_rng(11).random(6)
            wave = np.sin(2 * np.pi * p["frequency_hz"] * k * self.dt + phase)
            return x + p["amplitude_sigma"] * s * wave + self._white(k, p["white_sigma"])
        if t == "quantization":
            return self._quantize(x, p["resolution_sigma"])
        if t == "delay":
            d = int(p["steps"])
            return self._truth[max(0, k - d)] + self._white(k)
        if t == "dropout":
            dropped = k > 0 and self._rng(k, 4).random() < p["probability"]
            return self._measured[-1].copy() if dropped else x + self._white(k)
        if t == "scale_factor":
            gain = 1.0 + p["gain_std"] * self._static_rng(12).normal(size=6) * _SCALE_MASK
            return gain * x + self._white(k)
        if t == "combined":
            d = int(p["delay_steps"])
            y = (self._truth[max(0, k - d)]
                 + self._random_walk(k, p["rw_step_sigma"])
                 + self._gauss_markov(k, p["tau_s"], p["gm_sigma"])
                 + self._white(k, p["white_sigma"])
                 + self._spikes(k, p["spike_probability"], p["spike_amplitude_sigma"]))
            return self._quantize(y, p["resolution_sigma"])
        raise AssertionError(t)

    def describe(self):
        return {"noise_type": self.noise_type, "seed": self.seed, "scale": self.scale,
                "sigma_physical_units": self.sigma.tolist(), "dt_s": self.dt,
                "params": dict(self.params), "state_order": list(STATE_NAMES)}
