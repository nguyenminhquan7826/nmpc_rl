"""Offline model/metric contract; no native solver or UART needed."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"tools"))
from verify_train_transfer import verify, PA2B_RATES
from screen_train_transfer import critic_trace_metrics


class TransferProtocol(unittest.TestCase):
    def test_protocols(self):
        pa1, pa2, pa2b = (verify(ROOT, protocol) for protocol in ("PA1", "PA2", "PA2-B"))
        self.assertEqual(pa1["selected_protocol"], "PA1")
        self.assertEqual(pa2["selected_protocol"], "PA2")
        self.assertEqual(pa2b["selected_protocol"], "PA2-B")
        for mode in ("fixed", "actor_adapt"):
            self.assertEqual(pa2["models"][mode], pa2b["models"][mode])
        for mode in ("critic_adapt", "full_adapt"):
            self.assertEqual(pa2b["models"][mode]["critic_rates"], PA2B_RATES)

    def test_boundary_counts_and_last_update(self):
        model = {"critic_lower": np.ones(6), "critic_upper": np.full(6, 10.),
                 "fixed_qf": np.full(6, 2.)}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"trace.csv"
            before = [[5.]*6, [10., 5., 5., 5., 5., 5.]]
            after = [[10., 5., 5., 5., 5., 5.], [1., 5., 5., 5., 5., 5.]]
            with path.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow([f"p_{i}" for i in range(6)]+[f"p_after_{i}" for i in range(6)])
                w.writerows(x+y for x, y in zip(before, after))
            result = critic_trace_metrics(path, model)
            self.assertEqual(result["p_bounds_ok"], 1)
            self.assertEqual(result["p_bound_hits"], 2)
            self.assertEqual(result["p0_lo_hits"], 1)
            self.assertEqual(result["p0_hi_hits"], 1)
            self.assertEqual(result["p_peak_update_rel"], 4.5)


if __name__ == "__main__":
    unittest.main()
