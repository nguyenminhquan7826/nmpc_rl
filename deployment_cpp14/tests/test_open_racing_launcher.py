"""Official full-map launcher contract with a fake executable; never opens UART."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = Path("offline_validation/compact_v20_v010_20261205_141838/references/C_open_racing_v020.csv")
SETTINGS = Path("hardware_inputs_v20_timing/hardware_sign_corrected.settings")
MODELS = {"fixed": "T02.model", "actor_adapt": "PA2_T02_actor.model",
          "critic_adapt": "PA2B_T02_critic.model", "full_adapt": "PA2B_T02_full.model"}


@unittest.skipUnless(os.name == "posix", "Requires bash and POSIX executable")
class Launcher(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for rel in ("tools/run_open_racing.sh", "tools/verify_train_transfer.py", REFERENCE, SETTINGS):
            dst = self.root/rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT/rel, dst)
        for name in ("models", "results_v11_best"):
            (self.root/name).symlink_to(ROOT/name, target_is_directory=True)
        (self.root/"build").mkdir()
        runner = self.root/"build/hardware_runner"
        runner.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > invoked.txt\nexit 7\n')
        runner.chmod(0o755)
        self.env = dict(os.environ, PLOT_PYTHON=sys.executable)

    def run_launcher(self, *args, answer=""):
        return subprocess.run(["bash", str(self.root/"tools/run_open_racing.sh"), *args],
                              input=answer, capture_output=True, text=True, env=self.env,
                              timeout=30)

    def test_check_all_modes(self):
        for mode, model in MODELS.items():
            with self.subTest(mode=mode):
                r = self.run_launcher("--check", mode)
                self.assertEqual(r.returncode, 0, r.stdout+r.stderr)
                self.assertIn(f"Model: models/{model}", r.stdout)
                self.assertIn("14.4264934282 m", r.stdout)
                self.assertIn("Prediction vx upper: 0.30 m/s", r.stdout)
                self.assertIn("CHECK ONLY", r.stdout)
                self.assertFalse((self.root/"invoked.txt").exists())

    def test_invalid_profile_and_tampered_reference(self):
        r = self.run_launcher("--check", "fixed", "PA2-B", "", "vx024")
        self.assertNotEqual(r.returncode, 0)
        with (self.root/REFERENCE).open("a") as f:
            f.write("\n")
        r = self.run_launcher("--check", "fixed")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("Validated input changed", r.stderr)
        self.assertFalse((self.root/"invoked.txt").exists())

    def test_preflight_refusal_and_arguments_with_stub(self):
        r = self.run_launcher("full_adapt", answer="NO\n")
        self.assertNotEqual(r.returncode, 0)
        self.assertFalse((self.root/"invoked.txt").exists())
        # YES here only invokes the fake script in the temporary fixture.
        r = self.run_launcher("full_adapt", answer="YES\n")
        self.assertEqual(r.returncode, 7, r.stdout+r.stderr)
        args = (self.root/"invoked.txt").read_text().splitlines()
        for flag, value in {"--reference": str(REFERENCE), "--model": "models/PA2B_T02_full.model",
                            "--mode": "full_adapt", "--seed": "0", "--duration": "130"}.items():
            self.assertEqual(args[args.index(flag)+1], value)
        for flag in ("--tracking-ground-test", "--confirm-adaptive-ground",
                     "--confirm-clear-ground-cutoff-ready", "--confirm-speed020-preflight",
                     "--ground-vx-upper030", "--ground-open-racing"):
            self.assertIn(flag, args)

    def test_explicit_legacy_model_preserves_profile(self):
        r = self.run_launcher("--check", "fixed", "models/T02.model")
        self.assertEqual(r.returncode, 0, r.stdout+r.stderr)
        self.assertIn("Prediction vx upper: 0.24 m/s", r.stdout)
        self.assertFalse((self.root/"invoked.txt").exists())


if __name__ == "__main__":
    unittest.main()
