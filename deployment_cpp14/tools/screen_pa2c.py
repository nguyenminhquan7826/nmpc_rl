#!/usr/bin/env python3
import argparse
import hashlib
import runpy
from datetime import datetime
from pathlib import Path

import screen_train_transfer as screen

ROOT = Path(__file__).resolve().parents[1]

cfg = runpy.run_path(str(ROOT / "config/tuning.py"))

models = {
    "fixed": (
        "T02.model",
        "PA2C_T02_fixed.model"
    ),
    "actor_adapt": (
        "PA2_T02_actor.model",
        "PA2C_T02_actor.model"
    ),
    "critic_adapt": (
        "PA2B_T02_critic.model",
        "PA2C_T02_critic.model"
    ),
    "full_adapt": (
        "PA2B_T02_full.model",
        "PA2C_T02_full.model"
    ),
}

expected = {
    "actor_lr": (0.0001,),
    "actor_factors": (1,1,0.5,0.5,2,2,0.5,0.5),
    "critic_rates": (25000,25000,5000,2500,200000,200000),
    "gamma": (0.97,),
}

def verify_pa2c():
    screen.verify(protocol="PA2-B")

    manifest = {
        "protocol": "PA2-C",
        "models": {}
    }

    for mode, (source, target) in models.items():
        src = ROOT / "models" / source
        dst = ROOT / "models" / target

        before = cfg["parse"](src.read_bytes())
        after = cfg["parse"](dst.read_bytes())

        if after != {**before, **expected}:
            raise ValueError(
                f"Unexpected model change: {target}"
            )

        manifest["models"][mode] = {
            "model": target,
            "source": source,
            "sha256": hashlib.sha256(
                dst.read_bytes()
            ).hexdigest()
        }

        print(mode, target, "PASS")

    print("PA2-C MODEL VALIDATION: PASS")
    return manifest


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[301]
    )

    p.add_argument(
        "--nominal",
        type=Path,
        default=ROOT / (
            "offline_validation/"
            "stage32_clean_baseline_20261214_205133/"
            "inputs/nominal"
        )
    )

    p.add_argument(
        "--binary",
        type=Path,
        default=ROOT / "build" /
        "route_controller_calibration_noise_parity"
    )

    a = p.parse_args()
    a.protocol = "PA2-C"

    manifest = verify_pa2c()

    out = ROOT / "offline_validation" / (
        "train_transfer_pa2-c_" +
        datetime.now().strftime("%Y%m%d_%H%M%S")
    )

    out.mkdir(parents=True)
    rows = []

    for seed in a.seeds:
        a.seed = seed

        dest = (
            out if len(a.seeds) == 1
            else out / f"seed_{seed}"
        )

        if dest != out:
            dest.mkdir()

        print("\nRunning PA2-C seed:", seed)

        rows.extend(
            screen.run_seed(p, a, manifest, dest)
        )

        screen.cal.write_csv(
            out / "summary.csv", rows
        )

    passed = (
        len(rows) == 8 * len(a.seeds)
        and all(
            r["screen_guard_ok"] == 1 for r in rows
        )
    )

    print("\nRESULT:", out / "summary.csv")
    print("SCREEN:", "PASS" if passed else "FAIL")

    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
