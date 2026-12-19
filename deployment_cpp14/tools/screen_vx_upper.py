#!/usr/bin/env python3
"""Paired NMPC prediction-state vx upper bound 0.24/0.30 m/s screening; offline only, no serial access."""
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
    p.add_argument("--nominal", type=Path, help="Use an existing Stage32 nominal input directory")
    p.add_argument("--binary", type=Path, default=ROOT/"build/route_controller_calibration_noise_parity")
    p.add_argument("--seed", type=int, default=301)
    a = p.parse_args()
    if a.nominal:
        base = a.nominal.resolve()
        settings = base/"scenarios/reference_open_racing_clean_201/settings.txt"
        ref = base/"reference_open_racing.csv"
    else:
        settings = (ROOT/"offline_validation/model_pty_Original_V20_20261216_190610"
                    /"full_adapt/effective_settings.txt")
        ref = (ROOT/"offline_validation/compact_v20_v010_20261205_141838"
               /"references/C_open_racing_v020.csv")
    model = ROOT/"hardware_inputs_stage34/Original_V20.model"
    binary = a.binary.resolve()
    for path in (settings, ref, model, binary):
        if not path.is_file():
            p.error("Missing existing offline input/binary: "+str(path))
    if cal.sha(model) != "549a6c087c0954aa69805015b6e39265dcf2a52f52098f9ffe80e449d7ad0fbe":
        p.error("Original V20 hash mismatch")
    if a.nominal:
        raw = cal.read_fields(settings, "NMPC_ROUTE_V1")
    else:
        raw = cal.read_fields(settings, "NMPC_HARDWARE_V1")
        raw.update(plant_model=raw["model"], max_steps=[1500], ey=[0.], heading_rad=[0.],
                   initial_vx=[.08], tail_length=[.2], max_reference_speed=raw["max_speed"],
                   solver_penalty=[0.], failure_penalty=[0.], command_cap=[.1999])
    if not np.isclose(raw["Ts"][0], .08) or int(raw["N"][0]) != 10:
        p.error("Expected validated 80 ms, N=10 offline inputs")
    if not np.isclose(raw["command_cap"][0], .1999):
        p.error("Expected original 0.1999 m/s command cap")
    if not np.isclose(raw["state_upper"][0], .24):
        p.error("Expected baseline prediction-state vx upper bound 0.24 m/s")
    # max_reference_speed is the CAD validation ceiling, not the actual vref.
    if not np.isclose(raw["max_reference_speed"][0], .24):
        p.error(f"Expected original reference validation ceiling 0.24 m/s; got {raw['max_reference_speed'][0]}")
    if not np.isclose(raw["max_speed"][0], .24):
        p.error("Expected original actuator mapping max_speed 0.24 m/s")
    with ref.open(newline="") as stream:
        reference_rows = list(csv.DictReader(stream))
    try:
        vx_ref = np.asarray([float(row["vx_ref_mps"]) for row in reference_rows])
    except (KeyError, ValueError, TypeError) as e:
        p.error(f"Invalid reference velocity column: {e}")
    if not vx_ref.size or not np.allclose(vx_ref, .2, rtol=0, atol=1e-8):
        p.error("Expected actual reference vx of 0.20 m/s in reference CSV")
    print("Reference vx=0.20 m/s; CAD validation ceiling=0.24 m/s; command cap=0.1999 m/s")
    steps = int(raw["max_steps"][0])
    modes = ("fixed", "actor_adapt", "critic_adapt", "full_adapt")
    m = cal.read_fields(model, "AC_MODEL_V1")
    out = ROOT/"offline_validation"/("stage39_vx_upper_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True)
    (out/"manifest.json").write_text(json.dumps({
        "scope": "Offline simulated plant; not hardware approval",
        "seed": a.seed, "settings_sha256": cal.sha(settings),
        "reference_sha256": cal.sha(ref), "model_sha256": cal.sha(model),
        "binary_sha256": cal.sha(binary),
        "levels": ["clean", "high"], "modes": modes,
        "profiles": {"vx024":.24,"vx030":.30},
        "input_constraints_x2": [4,.4,.12],
        "reference_vx_mps": .2, "reference_validation_ceiling_mps": .24,
        "unchanged": ["command_cap","max_speed","max_reference_speed","state_lower","steering_absolute"]
    },indent=2)+"\n")
    rows = []
    for level in ("clean","high"):
        eps, noise = cal.tapes(steps,a.seed,level)
        for vx_max in (.24,.30):
            profile = "vx024" if vx_max == .24 else "vx030"
            d = {k:np.array(v,copy=True) for k,v in raw.items()}
            d.update(seed=[a.seed],epsilon=eps.ravel(),measurement_noise=noise.ravel(),
                     parity_profile=[6],observer_beta=[1.])
            d["input_lower"][0],d["input_upper"][0] = -4.,4.
            d["du_lower"][0],d["du_upper"][0] = -.4,.4
            d["du_lower"][1],d["du_upper"][1] = -.12,.12
            # Only the prediction-state upper bound differs within each pair.
            # Keep actuator mapping max_speed, command cap and ref unchanged.
            d["state_upper"][0] = vx_max
            case = out/f"{level}_{profile}"
            case.mkdir()
            sp = case/"settings.txt"
            cal.write_fields(sp,"NMPC_ROUTE_V1",d)
            for mode in modes:
                dest=case/mode
                dest.mkdir()
                trace=dest/"trace.csv"
                row=dict(noise=level,profile=profile,vx_upper_mps=vx_max,mode=mode,seed=a.seed,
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
                print(level, profile, mode, "exit=",row["exit_code"],
                      "goal=",row["reached_end"],"RMSE mm=",row.get("rmse_cte_mm","NA"),
                      "screen=",row["screen_guard_ok"],flush=True)
    print("RESULT:",out/"summary.csv")
    print("Offline only; does not validate motor overspeed, servo or physical safety.")
    return int(any(row["exit_code"] != 0 or not row["reached_end"]
                   or row.get("failed_solves") != 0 for row in rows))

if __name__ == "__main__":
    raise SystemExit(main())
