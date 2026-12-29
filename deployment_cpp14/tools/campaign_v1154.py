"""Offline-only V11.5.4 campaign inventory. Never opens a serial port or drives."""
import argparse
import csv
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROUTES = dict(A="A_figure_eight", B="B_hairpin_slalom",
              C="C_open_racing", D="D_spiral_slalom")
MODES = ("fixed", "actor_adapt", "critic_adapt", "full_adapt")
CASES = [(r, m) for r in ROUTES for m in MODES]
PATTERN = re.compile(r"V1154_HSE2_([ABCD])_(fixed|actor_adapt|critic_adapt|full_adapt)_(\d{8}_\d{6})")

def plan():
    for route, ref in ROUTES.items():
        path = ROOT / "examples/compact_refs_420x240_footprint_extended/references" / (ref+".csv")
        with path.open() as f:
            row = next(csv.DictReader(f))
        print(f"{route}: camera start X={float(row['X_ref_m'])+.30:.5f} m "
              f"Y={float(row['Y_ref_m']):.5f} m yaw={math.degrees(float(row['psi_ref_rad'])):.3f} deg")
        for mode in MODES:
            print(f"  bash tools/run_hse2_hardware.sh {route} {mode}")
    print("16 cases; one manually armed run per invocation. Record a separate tag CSV per run.")

def read_summary(path):
    return dict(line.split("=", 1) for line in path.read_text().splitlines() if "=" in line)

def evaluate(meta, audit):
    # Capture status and strict route success must not be confused.
    safe = all(meta.get(k) == "1" for k in ("stop_ack", "stationary_confirmed"))
    ready = (meta.get("hse2_hardware") == "1" and meta.get("ground_rehearsal") == "0"
             and meta.get("hse2_control") == "1" and meta.get("hse2_valid") == "1"
             and meta.get("hse2_clock_screen") == "1"
             and meta.get("tracking_missed_slots") == "0" and meta.get("active_invalid_tel") == "0"
             and meta.get("ground_test") == "1" and meta.get("state_estimator") == "hse2"
             and isinstance(audit, dict)
             and all(audit.get(k) is True for k in
                     ("replay_match", "covariance_positive_definite", "nis_consistent")))
    checked = meta.get("goal_checked") == "1"
    guard = [name for name in ("progress", "cte", "distance")
             if meta.get("goal_guard_"+name+"_ok") != "1"] if checked else []
    hse = [name for name in ("progress", "cte", "distance")
           if meta.get("goal_hse_"+name+"_ok") != "1"] if checked else []
    verified = (checked and meta.get("goal_controller_reached") == "1"
                and meta.get("goal_requires_hse") == "1" and not guard and not hse)
    passed = bool(safe and ready and verified and meta.get("route_goal_reached") == "1"
                  and meta.get("reason") == "completed")
    return dict(stop_confirmed=safe, capture_checked=ready, goal_checked=checked,
                guard_failed=guard, hse_failed=hse, strict_pass=passed,
                reason=meta.get("reason", "missing"))

def inventory(root):
    results = {case: [] for case in CASES}
    for path in sorted(root.iterdir()):
        match = PATTERN.fullmatch(path.name)
        if not path.is_dir() or not match:
            continue
        route, mode, _ = match.groups()
        try:
            meta = read_summary(path/"summary.txt")
            audit = json.loads((path/"hse2_audit.json").read_text())
            result = evaluate(meta, audit)
            # Check filename against manifest identity, not only timestamp.
            manifest = (path/"hse2_manifest.txt").read_text().splitlines()
            if f"route={route} mode={mode}" not in manifest or meta.get("mode") != mode:
                raise ValueError("run identity mismatch")
        except (OSError, ValueError) as exc:
            result = dict(strict_pass=False, reason=f"missing/invalid evidence: {exc}")
        results[(route, mode)].append(dict(run=path.name, **result))
    for (route, mode), attempts in results.items():
        print(f"{route} {mode:13s} attempts={len(attempts)} strict_pass={sum(x['strict_pass'] for x in attempts)}")
        for a in attempts:
            print(" ", json.dumps(a, ensure_ascii=False))
    print("cases logged:", sum(bool(a) for a in results.values()), "/ 16")
    print("cases strict PASS:", sum(any(a["strict_pass"] for a in v) for v in results.values()), "/ 16")
    print("AprilTag pairing and tracking accuracy are separate offline checks; inventory is Pi-only.")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "inventory"))
    p.add_argument("--root", type=Path, default=ROOT/"hardware_runs")
    a = p.parse_args()
    if a.action == "plan":
        plan()
    else:
        inventory(a.root)
