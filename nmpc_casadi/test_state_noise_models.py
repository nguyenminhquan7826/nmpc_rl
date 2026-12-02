"""Reproducibility and basic statistics of the measurement-noise library."""
import unittest

import numpy as np

from state_noise_models import BASE_STD, NOISE_TYPES, StateNoiseSensor

STATE = np.array([.1, .01, .2, .05, 3., 4.])


def run(sensor, steps, state=STATE):
    return np.array([sensor.measure(state, k)[1] for k in range(steps)])


class StateNoiseSensorTests(unittest.TestCase):
    def test_every_type_is_reproducible_and_finite(self):
        for name in NOISE_TYPES:
            a = run(StateNoiseSensor(name, seed=7), 300)
            b = run(StateNoiseSensor(name, seed=7), 300)
            np.testing.assert_array_equal(a, b, err_msg=name)
            self.assertTrue(np.isfinite(a).all(), name)
            self.assertEqual(a.shape, (300, 6))

    def test_reset_at_step_zero_repeats_sequence(self):
        for name in NOISE_TYPES:
            s = StateNoiseSensor(name, seed=3)
            first = run(s, 100)
            second = run(s, 100)  # env.reset() calls measure(..., 0) again
            np.testing.assert_array_equal(first, second, err_msg=name)

    def test_different_seeds_differ(self):
        for name in NOISE_TYPES:
            if name == "quantization":  # deterministic by design
                continue
            a = run(StateNoiseSensor(name, seed=1), 200)
            b = run(StateNoiseSensor(name, seed=2), 200)
            self.assertFalse(np.array_equal(a, b), name)

    def test_zero_scale_is_noise_free_except_state_dependent_models(self):
        for name in NOISE_TYPES:
            if name in ("delay", "combined", "scale_factor", "dropout"):
                continue
            noise = run(StateNoiseSensor(name, seed=0, scale=0.0), 50)
            np.testing.assert_allclose(noise, 0.0, atol=1e-15, err_msg=name)

    def test_white_models_have_target_std(self):
        sigma = np.asarray(BASE_STD)
        for name in ("gaussian", "uniform", "laplace", "student_t", "gauss_markov"):
            noise = run(StateNoiseSensor(name, seed=11), 20000)
            ratio = noise.std(axis=0) / sigma
            tol = 0.25 if name in ("student_t", "gauss_markov") else 0.05
            np.testing.assert_allclose(ratio, 1.0, rtol=tol, err_msg=name)
            np.testing.assert_allclose(noise.mean(axis=0) / sigma, 0.0,
                                       atol=0.3 if name == "gauss_markov" else 0.05,
                                       err_msg=name)

    def test_quantization_error_bounded_by_half_resolution(self):
        s = StateNoiseSensor("quantization", seed=0)
        delta = s.params["resolution_sigma"] * s.sigma
        rng = np.random.default_rng(0)
        for k in range(200):
            _, noise = s.measure(rng.normal(size=6), k)
            self.assertTrue(np.all(np.abs(noise) <= delta / 2 + 1e-12))

    def test_delay_returns_old_true_state(self):
        s = StateNoiseSensor("delay", seed=0, scale=0.0)
        states = [np.full(6, float(k)) for k in range(10)]
        measured = [s.measure(x, k)[0] for k, x in enumerate(states)]
        d = s.params["steps"]
        for k in range(10):
            np.testing.assert_array_equal(measured[k], states[max(0, k - d)])

    def test_dropout_holds_previous_measurement(self):
        s = StateNoiseSensor("dropout", seed=0, probability=0.5)
        prev = None
        held = 0
        for k in range(200):
            m, _ = s.measure(np.full(6, float(k)), k)
            if prev is not None and np.array_equal(m, prev):
                held += 1
            prev = m
        self.assertTrue(60 < held < 140)

    def test_impulse_spike_rate(self):
        s = StateNoiseSensor("impulse", seed=5)
        noise = run(s, 20000)
        big = np.abs(noise) > 5 * np.asarray(BASE_STD)
        self.assertAlmostEqual(big.mean(), s.params["probability"], delta=0.005)

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            StateNoiseSensor("pink")
        with self.assertRaises(ValueError):
            StateNoiseSensor("gaussian", seed=-1)
        with self.assertRaises(ValueError):
            StateNoiseSensor("gaussian", probability=0.1)
        s = StateNoiseSensor("gaussian")
        with self.assertRaises(ValueError):
            s.measure(STATE, 1)  # must start at step 0
        with self.assertRaises(ValueError):
            s.measure(STATE[:5], 0)


if __name__ == "__main__":
    unittest.main()
