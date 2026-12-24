import os
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import start


class TestCameraPose(unittest.TestCase):
    def test_camera_csv_starts(self):
        for route, x, y, yaw in [
            ("A", "2.6464131852", "1.0599982836", "133.785645"),
            ("B", "1.0161508148", ".3553217923", "7.009451"),
            ("C", ".7781067153", "2.0262208459", "336.242821"),
            ("D", "2.1858088578", ".6511727672", "69.584979"),
        ]:
            result = subprocess.check_output(
                ["bash", "tools/run_pose.sh", route, "check", x, y, yaw], cwd=ROOT, text=True)
            self.assertIn("distance 0.000 cm", result)

    def test_runner_sign_and_mode(self):
        for mode in ("fixed", "actor_adapt", "critic_adapt", "full_adapt"):
            args = ["start.py", "--camera", "A", mode, "2.6544", "1.0572", "132.40"]
            with patch.object(sys, "argv", args), patch.object(os, "execvpe") as execute:
                start.main()
                _, command, env = execute.call_args.args
                self.assertEqual(command[-1], mode)
                self.assertEqual(env["STATE_ESTIMATOR"], "ekf")
                self.assertEqual(env["START_POSE"], "manual")
                self.assertAlmostEqual(float(env["START_DX_CM"]), -.79868148)
                self.assertAlmostEqual(float(env["START_DY_CM"]), .27982836)
                self.assertAlmostEqual(float(env["START_DYAW_DEG"]), 1.38564516)
                self.assertIn("2.6544,1.0572,132.4", env["CAMERA_POSE_ROW"])

    def test_bad_input(self):
        for xyz in ["2.346 1.06 134", "2.646 1.06 130", "nan 1 134", "264 106 134"]:
            result = subprocess.run(["bash", "tools/run_pose.sh", "A", "check", *xyz.split()],
                                    cwd=ROOT, capture_output=True)
            self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main()
