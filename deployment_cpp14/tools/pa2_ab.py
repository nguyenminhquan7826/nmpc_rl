#!/usr/bin/env python3
"""Replay PA2 baseline settings offline; compare PA2, PA2-A and PA2-B.
Only Critic-active modes are repeated. No serial or hardware access.
"""
import argparse
import json
import shutil
import subprocess
import sys
import tarfile
from datetime import datetime
from pathlib import Path

import numpy as np

from screen_train_transfer import ROOT, cal, critic_trace_metrics
from verify_train_transfer import read_model, verify, require

MODES = ("critic_adapt", "full_adapt")
LEVELS = ("clean", "high")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True,
                   help="Single-seed PA2 screening directory containing manifest.json")
    p.add_argument("--reference", type=Path, default=ROOT/"offline_validation/stage32_clean_baseline_20261214_205133/inputs/nominal/reference_open_racing.csv")
    p.add_argument("--binary", type=Path, default=ROOT/"build"/("route_controller_calibration_noise_parity.exe" if sys.platform == "win32" else "route_controller_calibration_noise_parity"))
    a = p.parse_args()
    base, ref, binary = a.baseline.resolve(), a.reference.resolve(), a.binary.resolve()
    pa2, pa2b = verify(protocol="PA2"), verify(protocol="PA2-B")
    baseline = json.loads((base/"manifest.json").read_text())
    require(baseline["protocol"] == "PA2", "Expected PA2 baseline")
    require(cal.sha(binary) == baseline["binary_sha256"], "Baseline binary changed")
    require(cal.sha(ref) == baseline["reference_sha256"], "Baseline reference changed")
    seed = int(baseline["seed"])
    for mode in MODES:
        require(cal.sha(ROOT/"models"/pa2["models"][mode]["model"]) ==
                baseline["model_sha256"][mode], "Baseline model changed: " + mode)
    out = ROOT/"offline_validation"/("pa2_ab_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True)
    metadata = {"baseline": str(base), "baseline_manifest_sha256": cal.sha(base/"manifest.json"),
                "binary_sha256": cal.sha(binary), "reference_sha256": cal.sha(ref),
                "seed": seed, "scope": "Offline only; no hardware approval", "models": {}, "settings": {}}
    rows = []
    for mode in MODES:
        src = ROOT/"models"/pa2["models"][mode]["model"]
        original = read_model(src)
        for tag in ("PA2", "PA2-A", "PA2-B"):
            model = src
            if tag != "PA2":
                model = out/(tag+"_"+mode+".model")
                if tag == "PA2-B":
                    shutil.copyfile(ROOT/"models"/pa2b["models"][mode]["model"], model)
                    rates = [7500, 75000, 15000, 5625, 2250000, 2250000]
                else:
                    rates = [7500, 75000, 15000, 11250, 2250000, 2250000]
                    lines = src.read_text().splitlines()
                    idx, = [i for i, line in enumerate(lines) if line.startswith("critic_rates ")]
                    lines[idx] = "critic_rates 6 " + " ".join(map(str, rates))
                    model.write_text("\n".join(lines)+"\n")
                current = read_model(model)
                require(current.keys() == original.keys(), "Unexpected model fields")
                for key, value in original.items():
                    require(np.array_equal(current[key], rates if key == "critic_rates" else value),
                            f"{tag} {mode}: unexpected change in {key}")
            m = read_model(model)
            metadata["models"][f"{tag}/{mode}"] = {"sha256": cal.sha(model),
                                                   "critic_rates": m["critic_rates"].tolist()}
            for level in LEVELS:
                old = base/(level+"_vx030")/mode
                settings = old/"settings.txt"
                fields = cal.read_fields(settings, "NMPC_ROUTE_V1")
                require(int(fields["seed"][0]) == seed, "Baseline seed mismatch")
                metadata["settings"][f"{level}/{mode}"] = cal.sha(settings)
                dest = old
                code = 0
                if tag != "PA2":
                    dest = out/tag/level/mode
                    dest.mkdir(parents=True)
                    shutil.copyfile(settings, dest/"settings.txt")
                    try:
                        with (dest/"native.log").open("w") as log:
                            proc = subprocess.run([str(binary), str(model), str(ref),
                                str(dest/"settings.txt"), str(dest/"trace.csv"), mode],
                                stdout=log, stderr=subprocess.STDOUT, timeout=180)
                        code = proc.returncode
                    except (OSError, subprocess.TimeoutExpired) as e:
                        code = -1
                        (dest/"error.txt").write_text(str(e))
                row = dict(variant=tag, mode=mode, noise=level, seed=seed,
                           exit_code=code, guard=0)
                try:
                    trace = dest/"trace.csv"
                    summary = cal.read_fields(str(trace)+".summary", "ROUTE_SUMMARY_V1")
                    row.update(cal.metrics(trace, m))
                    row.update(critic_trace_metrics(trace, m))
                    row.update(vx_lo=row["p0_lo_hits"], vx_hi=row["p0_hi_hits"],
                               r_hi=row["p3_hi_hits"],
                               actor_updates=int(summary["actor_updates"][0]),
                               critic_updates=int(summary["critic_updates"][0]))
                    row["guard"] = int(code == 0 and summary["reached_end"][0] == 1
                        and row["failed_solves"] == 0 and row["finite_metrics"]
                        and row["p_bounds_ok"] == 1 and row["measured_cte_peak_mm"] <= 50
                        and row["measured_heading_peak_deg"] <= np.degrees(.15)
                        and row["critic_updates"] == row["steps"]
                        and (row["actor_updates"] > 0 if mode == "full_adapt" else row["actor_updates"] == 0))
                except (OSError, ValueError, KeyError, IndexError) as e:
                    row["error"] = str(e)
                rows.append(row)
                cal.write_csv(out/"comparison.csv", rows)
                (out/"manifest.json").write_text(json.dumps(metadata, indent=2)+"\n")
                print(tag, mode, level, "guard", row["guard"],
                      "RMSE", row.get("rmse_cte_mm", "NA"), "bound hits",
                      row.get("p_bound_hits", "NA"), flush=True)
    archive = Path(str(out)+".tar.gz")
    with tarfile.open(archive, "w:gz") as f:
        f.add(out, arcname=out.name)
    print("RESULT:", archive)
    return int(len(rows) != 12 or not all(row["guard"] for row in rows))


if __name__ == "__main__":
    sys.exit(main())
