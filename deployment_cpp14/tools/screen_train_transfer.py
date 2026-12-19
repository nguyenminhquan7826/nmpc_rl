#!/usr/bin/env python3
"""Four-mode TRAIN transfer screening with matched T02 settings; offline only, no serial access."""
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
from verify_train_transfer import verify

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nominal", type=Path, default=ROOT/"offline_validation/stage32_clean_baseline_20261214_205133/inputs/nominal")
    seeds = p.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, default=301)
    seeds.add_argument("--seeds", type=int, nargs="+", help="Run matched four-mode screening for each seed")
    p.add_argument("--binary", type=Path, default=ROOT/"build"/("route_controller_calibration_noise_parity.exe" if sys.platform == "win32" else "route_controller_calibration_noise_parity"))
    p.add_argument("--protocol", choices=("PA1", "PA2", "PA2-B"), default="PA2-B")
    a = p.parse_args()
    seed_list = a.seeds if a.seeds is not None else [a.seed]
    if len(set(seed_list)) != len(seed_list) or any(s < 0 for s in seed_list):
        p.error("Seeds must be distinct nonnegative integers")
    manifest = verify(protocol=a.protocol)
    out = ROOT/"offline_validation"/("train_transfer_"+a.protocol.lower()+"_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True)
    all_rows = []
    for seed in seed_list:
        a.seed = seed
        dest = out if len(seed_list) == 1 else out/f"seed_{seed}"
        if dest != out:
            dest.mkdir()
        all_rows.extend(run_seed(p, a, manifest, dest))
        cal.write_csv(out/"summary.csv", all_rows)
    passed = len(all_rows) == 8*len(seed_list) and all(row["screen_guard_ok"] == 1 for row in all_rows)
    print("RESULT:", out/"summary.csv")
    print("SCREEN:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


def critic_trace_metrics(trace, model):
    """Count exact post-update boundary occupancy, not attempted raw clipping events."""
    data = np.genfromtxt(trace, delimiter=",", names=True, encoding="utf-8", ndmin=1)
    before = np.column_stack([data[f"p_{i}"] for i in range(6)])
    after = np.column_stack([data[f"p_after_{i}"] for i in range(6)])
    lo, hi = model["critic_lower"], model["critic_upper"]
    counts = {f"p{i}_lo_hits": int(np.sum(after[:, i] == lo[i])) for i in range(6)}
    counts.update({f"p{i}_hi_hits": int(np.sum(after[:, i] == hi[i])) for i in range(6)})
    counts["p_bound_hits"] = sum(counts.values())
    counts["p_bounds_ok"] = int(np.isfinite(before).all() and np.isfinite(after).all()
                               and np.all(before >= lo) and np.all(before <= hi)
                               and np.all(after >= lo) and np.all(after <= hi))
    counts["p_peak_update_rel"] = float(np.max(np.abs((after-before)/model["fixed_qf"])))
    counts["vx1"] = float(after[0, 0])
    counts["vx2"] = float(after[min(1, len(after)-1), 0])
    counts["peak_dvx"] = float(np.max(np.abs(after[:, 0]-before[:, 0])))
    return counts


def run_seed(p, a, manifest, out):
    models = {mode: ROOT/"models"/entry["model"] for mode, entry in manifest["models"].items()}
    base = a.nominal.resolve()
    settings = base/"scenarios/reference_open_racing_clean_201/settings.txt"
    ref = base/"reference_open_racing.csv"
    binary = a.binary.resolve()
    for path in (settings, ref, binary, *models.values()):
        if not path.is_file():
            p.error("Missing existing offline input/binary: "+str(path))
    raw = cal.read_fields(settings, "NMPC_ROUTE_V1")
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
    (out/"manifest.json").write_text(json.dumps({
        "scope": "Offline simulated plant; not hardware approval",
        "protocol": a.protocol,
        "seed": a.seed, "settings_sha256": cal.sha(settings),
        "reference_sha256": cal.sha(ref), "model_sha256": {k:cal.sha(v) for k,v in models.items()},
        "initialization_manifest": manifest,
        "binary_sha256": cal.sha(binary),
        "levels": ["clean", "high"], "modes": list(models),
        "profiles": {"vx030":.30},
        "input_constraints_x2": [4,.4,.12],
        "reference_vx_mps": .2, "reference_validation_ceiling_mps": .24,
        "unchanged": ["command_cap","max_speed","max_reference_speed","state_lower","steering_absolute"]
    },indent=2)+"\n")
    rows = []
    for level in ("clean","high"):
        eps, noise = cal.tapes(steps,a.seed,level)
        for vx_max in (.30,):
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
            for mode, model in models.items():
                m = cal.read_fields(model, "AC_MODEL_V1")
                # A transferred Actor uses the TRAIN feature scale in native C++.
                mode_settings = {k:np.array(v,copy=True) for k,v in d.items()}
                if mode in ("actor_adapt","full_adapt"):
                    mode_settings["feature_length"] = m["train_length"].copy()
                dest=case/mode
                dest.mkdir()
                trace=dest/"trace.csv"
                sp_mode=dest/"settings.txt"
                cal.write_fields(sp_mode,"NMPC_ROUTE_V1",mode_settings)
                row=dict(protocol=a.protocol,noise=level,profile=profile,vx_upper_mps=vx_max,mode=mode,seed=a.seed,
                         exit_code=-1,reached_end=0,screen_guard_ok=0)
                try:
                    with (dest/"native.log").open("w") as log:
                        proc=subprocess.run([str(binary),str(model),str(ref),str(sp_mode),str(trace),mode],
                                            stdout=log,stderr=subprocess.STDOUT,timeout=180)
                    row["exit_code"]=proc.returncode
                    if trace.is_file() and Path(str(trace)+".summary").is_file():
                        row.update(cal.metrics(trace,m))
                        row.update(critic_trace_metrics(trace,m))
                        ns=cal.read_fields(str(trace)+".summary","ROUTE_SUMMARY_V1")
                        row["reached_end"]=int(ns["reached_end"][0])
                        row["actor_updates"]=int(ns["actor_updates"][0])
                        row["critic_updates"]=int(ns["critic_updates"][0])
                        row["screen_guard_ok"]=int(proc.returncode==0 and row["reached_end"]==1
                            and row["failed_solves"]==0 and row["finite_metrics"] and row["p_bounds_ok"]==1
                            and row["measured_cte_peak_mm"]<=50
                            and row["measured_heading_peak_deg"]<=np.degrees(.15)
                            and (row["actor_updates"]>0 if mode in ("actor_adapt","full_adapt") else row["actor_updates"]==0)
                            and (row["critic_updates"]==row["steps"] if mode in ("critic_adapt","full_adapt") else row["critic_updates"]==0))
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
    return rows

if __name__ == "__main__":
    sys.exit(main())
