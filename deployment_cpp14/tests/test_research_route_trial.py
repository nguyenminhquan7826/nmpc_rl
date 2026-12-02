"""Offline settings regression; no motor or serial."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

DEPLOY = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("research_route_trial", DEPLOY / "tools/research_route_trial.py")
trial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trial)


class Tests(unittest.TestCase):
    def test_research_reward_and_hardware_constraints(self):
        manifest = json.loads(trial.CONFIG.read_text())
        c = manifest["checkpoint_config"]
        self.assertEqual(c["gamma"], .94)
        self.assertEqual(trial.digest(trial.REFERENCE), manifest["reference_sha256"])
        h = dict(N=[10], Ts=[.08], max_speed=[.15],
                 state_lower=[0, -float("inf"), -float("inf"), -4, -float("inf"), -float("inf")],
                 input_upper=[2, .39855], task_q=c["Qe_fixed"], task_r=c["Re_fixed"])
        s = trial.route_settings(h, c, 2, 0, .05, [0.] * 16)
        self.assertEqual(s["N"], [10])
        self.assertEqual(s["Ts"], [.08])
        self.assertEqual(s["solver_penalty"], [10.])
        self.assertEqual(s["failure_penalty"], [100.])
        self.assertEqual(s["ey"], [.05])
        self.assertEqual(s["input_upper"], h["input_upper"])
        self.assertEqual(s["state_lower"], h["state_lower"])
        self.assertEqual(s["max_reference_speed"], [.15])
        self.assertNotIn("epsilon", h)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.txt"
            trial.write_fields(path, "NMPC_ROUTE_V1", s)
            self.assertEqual(trial.read_fields(path, "NMPC_ROUTE_V1"), s)
        for bad in (dict(h, N=[20]), dict(h, Ts=[.071]), dict(h, task_q=[1]*6)):
            with self.assertRaises(ValueError):
                trial.route_settings(bad, c, 2, 0, .05, [0.] * 16)


if __name__ == "__main__":
    unittest.main()
