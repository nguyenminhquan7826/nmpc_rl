#!/usr/bin/env python3
"""Paired x2/x4 NMPC constraint screening, simulation only; no serial access."""
import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stage32_calibration"))
import calibrate_stage32 as cal

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nominal", type=Path, default=ROOT/"offline_validation/stage32_clean_baseline_20261214_205133/inputs/nominal")
    p.add_argument("--seed", type=int, default=301)
    a = p.parse_args()
    base = a.nominal.resolve()
    settings = base/"scenarios/reference_open_racing_clean_201/settings.txt"
    ref = base/"reference_open_racing.csv"
    model = ROOT/"hardware_inputs_stage34/Original_V20.model"
    binary = ROOT/"build/route_controller_calibration_noise_parity"
    for path in (settings, ref, model, binary):
        if not path.is_file():
            p.error("Missing existing offline input/binary: "+str(path))
    if cal.sha(model) != "549a6c087c0954aa69805015b6e39265dcf2a52f52098f9ffe80e449d7ad0fbe":
        p.error("Original V20 hash mismatch")
    raw = cal.read_fields(settings, "NMPC_ROUTE_V1")
    if not np.isclose(raw["Ts"][0], .08) or int(raw["N"][0]) != 10:
        p.error("Expected validated 80 ms, N=10 offline inputs")
    if not np.isclose(raw["command_cap"][0], .1999):
        p.error("Expected original 0.1999 m/s command cap")
    steps = int(raw["max_steps"][0])
    m = cal.read_fields(model, "AC_MODEL_V1")
    out = ROOT/"offline_validation"/("stage38_constraints_x4_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True)
    (out/"manifest.json").write_text(json.dumps({
        "scope": "Offline simulated plant; not hardware approval",
        "seed": a.seed, "settings_sha256": cal.sha(settings),
        "reference_sha256": cal.sha(ref), "model_sha256": cal.sha(model),
        "binary_sha256": cal.sha(binary),
        "levels": ["clean", "high"], "modes": ["fixed", "full_adapt"],
        "profiles": {"x2":[4,.4,.12],"x4":[8,.8,.24]}
    },indent=2)+"\n")
    rows = []
    for level in ("clean","high"):
        eps, noise = cal.tapes(steps,a.seed,level)
        for factor in (2,4):
            d = {k:np.array(v,copy=True) for k,v in raw.items()}
            d.update(seed=[a.seed],epsilon=eps.ravel(),measurement_noise=noise.ravel(),
                     parity_profile=[6],observer_beta=[1.])
            d["input_lower"][0],d["input_upper"][0] = -2.*factor,2.*factor
            d["du_lower"][0],d["du_upper"][0] = -.2*factor,.2*factor
            d["du_lower"][1],d["du_upper"][1] = -.06*factor,.06*factor
            case = out/f"{level}_x{factor}"
            case.mkdir()
            sp = case/"settings.txt"
            cal.write_fields(sp,"NMPC_ROUTE_V1",d)
            for mode in ("fixed","full_adapt"):
                dest=case/mode
                dest.mkdir()
                trace=dest/"trace.csv"
                row=dict(noise=level,profile=f"x{factor}",mode=mode,seed=a.seed,
                         exit_code=-1,reached_end=0,screen_guard_ok=0)
                try:
                    with (dest/"native.log").open("w") as log:
                        proc=subprocess.run([str(binary),str(model),str(ref),str(sp),str(trace),mode],
                                            stdout=log,stderr=subprocess.STDOUT,timeout=180)
                    row["exit_code"]=proc.returncode
                    if trace.is_file() and Path(str(trace)+".summary").is_file():
                        row.update(cal.metrics(trace,m))
                        ns=cal.read_fields(str(trace)+".summary","ROUTE_SUMMARY_V1")
                        row["reached_end"]=int(ns["reached_end"][0])
                        row["actor_updates"]=int(ns["actor_updates"][0])
                        row["critic_updates"]=int(ns["critic_updates"][0])
                        row["screen_guard_ok"]=int(proc.returncode==0 and row["reached_end"]==1
                            and row["failed_solves"]==0 and row["finite_metrics"]
                            and row["measured_cte_peak_mm"]<=50
                            and row["measured_heading_peak_deg"]<=np.degrees(.15))
                except (OSError,ValueError,KeyError,IndexError,subprocess.TimeoutExpired) as e:
                    row["error"]=str(e)
                rows.append(row)
                keys=list(dict.fromkeys(k for r in rows for k in r))
                with (out/"summary.csv").open("w",newline="") as f:
                    w=csv.DictWriter(f,fieldnames=keys)
                    w.writeheader()
                    w.writerows(rows)
                print(level, f"x{factor}", mode, "exit=",row["exit_code"],
                      "goal=",row["reached_end"],"RMSE mm=",row.get("rmse_cte_mm","NA"),
                      "screen=",row["screen_guard_ok"],flush=True)
    print("RESULT:",out/"summary.csv")
    print("Offline only; does not validate motor overspeed, servo or physical safety.")

if __name__ == "__main__":
    main()
