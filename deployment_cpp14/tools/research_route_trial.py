"""Offline reproduction and hardware-constrained trials; never opens serial.

Research profile delegates to the original Python/C++ parity driver.
Hardware profile keeps calibrated hardware constraints, using the same
evaluation model, learning penalties, seed tape and initial offset.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

DEPLOY = Path(__file__).resolve().parents[1]
ROOT = DEPLOY.parent
CONFIG = DEPLOY / "examples/research_v20/B_hairpin_slalom/evaluation_config.json"
CHECKPOINT = DEPLOY / "results_v20/eval_giun/checkpoint_best_frozen.npz"
REFERENCE = DEPLOY / "examples/research_v20/B_hairpin_slalom/reference.csv"
MODES = ("fixed", "actor_adapt", "critic_adapt", "full_adapt")
RESEARCH_COMMIT = "b03e8027482b9460c756c674149959d56dd839fd"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_fields(path, header):
    lines = Path(path).read_text().splitlines()
    if not lines or lines[0] != header:
        raise ValueError("Unexpected numeric file header: " + str(path))
    result = {}
    for line in lines[1:]:
        key, count, *values = line.split()
        if key in result or int(count) != len(values):
            raise ValueError("Invalid numeric field: " + key)
        result[key] = [float(v) for v in values]
    return result


def write_fields(path, header, fields):
    with Path(path).open("w") as f:
        f.write(header + "\n")
        for key, values in fields.items():
            f.write(key + " " + str(len(values)) + " " +
                    " ".join(format(float(v), ".17g") for v in values) + "\n")


def route_settings(hardware, learning, steps, seed, ey, epsilon):
    # N is the prediction horizon, not the 20-step Actor advantage horizon.
    if hardware.get("N") != [10] or hardware.get("Ts") != [0.08]:
        raise ValueError("Re-prepare a new N=10/Ts=80ms hardware input directory")
    if hardware.get("task_q") != learning["Qe_fixed"] or hardware.get("task_r") != learning["Re_fixed"]:
        raise ValueError("Hardware reward weights differ from research")
    if len(epsilon) != steps * 8:
        raise ValueError("Invalid epsilon tape length")
    return dict(hardware, max_steps=[steps], seed=[seed], ey=[ey],
                heading_rad=[0.0], tail_length=[0.2],
                max_reference_speed=hardware["max_speed"],
                solver_penalty=[learning["train_solver_failure_penalty"]],
                failure_penalty=[learning["train_failure_terminal_penalty"]],
                epsilon=epsilon)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=("research", "hardware"), required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--binary", type=Path, default=DEPLOY / "build/route_controller")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--ey", type=float, default=0.05)
    a = p.parse_args()
    if a.output.exists() or not a.binary.is_file():
        p.error("Use a new output directory and build route_controller first")
    config = json.loads(a.config.read_text())
    steps = a.max_steps if a.max_steps is not None else (
        int(config["settings"]["max_steps"]) if a.profile == "research" and
        (a.reference is None or a.reference.name == "reference.csv") else 6000)
    if not 1 <= steps <= 100000 or not 0 <= a.seed <= 2147483647 or not math.isfinite(a.ey):
        p.error("Invalid steps, seed or initial offset")
    learning = config["checkpoint_config"]
    if not a.checkpoint.is_file():
        p.error("Missing original frozen checkpoint: " + str(a.checkpoint))
    if digest(a.checkpoint) != config["checkpoint_sha256"]:
        p.error("Checkpoint SHA256 does not match original research evaluation")
    if a.profile == "research":
        if a.inputs is not None:
            p.error("--inputs is only for hardware profile")
        if a.reference is None and a.config.resolve() != CONFIG.resolve():
            p.error("Pass --reference explicitly with a custom evaluation config")
        reference = a.reference or REFERENCE
        if (a.reference is None or reference.name == "reference.csv" or
                reference.name == Path(config["settings"]["reference"].replace(chr(92), "/")).name) and digest(reference) != config["reference_sha256"]:
            p.error("Original reference SHA256 mismatch")
        # Original baseline N=10, Ts=.071, steering and state constraints.
        return subprocess.call([
            sys.executable, str(DEPLOY / "tools/compare_route.py"),
            "--checkpoint", str(a.checkpoint), "--config", str(a.config),
            "--reference", str(reference), "--output", str(a.output),
            "--binary", str(a.binary), "--max-steps", str(steps),
            "--seed", str(a.seed), "--ey", str(a.ey), "--heading-deg", "0",
            "--start", "initial_heads", "--horizon", "20",
            "--design", "full_horizon", "--feature-scale", "route"])
    if a.inputs is None or a.reference is not None:
        p.error("Hardware profile requires --inputs and uses its reference.csv")
    import numpy as np
    model = a.inputs / "initial.model"
    ref = a.inputs / "reference.csv"
    settings = a.inputs / "hardware.settings"
    manifest = json.loads((a.inputs / "manifest.json").read_text())
    exported = json.loads((a.inputs / "initial.model.json").read_text())
    for key, path in (("native_model_sha256", model), ("settings_sha256", settings),
                      ("reference_sha256", ref)):
        if manifest[key] != digest(path):
            p.error("Prepared input digest mismatch: " + key)
    if (manifest["checkpoint_sha256"] != config["checkpoint_sha256"]
            or exported["checkpoint_sha256"] != config["checkpoint_sha256"]
            or exported["native_model_sha256"] != digest(model)
            or exported["config_sha256"] != digest(a.config)
            or exported["start"] != "initial_heads"
            or exported["horizon"] != 20 or exported["design"] != "full_horizon"):
        p.error("Prepared model does not match original evaluation protocol")
    tape = np.random.default_rng(a.seed).standard_normal((steps, 8))
    fields = route_settings(read_fields(settings, "NMPC_HARDWARE_V1"),
                            learning, steps, a.seed, a.ey, tape.ravel())
    a.output.mkdir(parents=True)
    np.save(a.output / "epsilon.npy", tape)
    settings_path = a.output / "settings.txt"
    write_fields(settings_path, "NMPC_ROUTE_V1", fields)
    (a.output / "manifest.json").write_text(json.dumps({
        "research_commit": RESEARCH_COMMIT, "profile": "hardware_offline",
        "evaluation_config": str(a.config.resolve()), "gamma": learning["gamma"],
        "seed": a.seed, "ey_m": a.ey, "max_steps": steps,
        "source_inputs": str(a.inputs.resolve()),
        "checkpoint_sha256": digest(a.checkpoint), "config_sha256": digest(a.config),
        "reference_sha256": digest(ref), "native_model_sha256": digest(model),
        "settings_sha256": digest(settings_path), "binary_sha256": digest(a.binary),
        "epsilon_sha256": digest(a.output / "epsilon.npy"),
        "scope": "RK4 simulation; no actuator, UART, servo quantization or real feedback",
    }, indent=2) + "\n")
    rows = []
    for mode in MODES:
        dest = a.output / (mode + ".csv")
        print("Running", mode, flush=True)
        with (a.output / (mode + ".log")).open("w") as log:
            rc = subprocess.call([str(a.binary.resolve()), str(model.resolve()),
                                  str(ref.resolve()), str(settings_path.resolve()),
                                  str(dest.resolve()), mode], stdout=log, stderr=subprocess.STDOUT)
        if rc not in (0, 2, 3):
            raise RuntimeError("Native trial failed: " + mode)
        summary = read_fields(str(dest) + ".summary", "ROUTE_SUMMARY_V1")
        row = {"mode": mode, "exit_code": rc, **{k: v[0] for k, v in summary.items()}}
        rows.append(row)
        print(row, flush=True)
        with (a.output / "summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return 0 if all(row["exit_code"] == 0 for row in rows) else 4


if __name__ == "__main__":
    raise SystemExit(main())
