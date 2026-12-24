"""Offline endpoint screening. Input CSV manifest has route,run,tag columns."""
import argparse
import csv
import io
import subprocess
from pathlib import Path

import numpy as np


def read(source):
    return np.genfromtxt(source, names=True, delimiter=",", dtype=None, encoding="utf8")


def screen(row, args, gains):
    run = Path(row["run"])
    tag = read(row["tag"])
    tail = tag[tag["tracking_valid"] == 1][-10:]
    if len(tail) < 10 or np.max(abs(tail["v_mps"])) > .02:
        raise ValueError(f"Missing stationary AprilTag endpoint: {run}")
    end = np.array([np.median(tail["x_m"]) - args.dx, np.median(tail["y_m"])])
    states = read(run / "tracking_states.csv")
    states = states[states["accepted"] == 1]
    clock = np.polyfit(states["enc_ms"] * .001, states["host_s"], 1)[0]
    errors = []
    for scale in [None, *gains]:
        cmd = [args.binary, str(run), "ekf"]
        if scale is not None:
            cmd.append(str(scale))
        replay = read(io.StringIO(subprocess.check_output(cmd, text=True)))
        if not np.array_equal(replay["packet_seq"], states["packet_seq"]):
            raise ValueError(f"Packet mismatch: {run}")
        if scale is None:
            for field, actual in zip(("x_m", "y_m", "yaw_rad", "r_radps"),
                                     ("physical_x", "physical_y", "physical_yaw", "physical_r")):
                np.testing.assert_allclose(replay[field], states[actual], atol=1e-9, rtol=0)
            continue
        errors.append(1000 * np.linalg.norm(end - [replay["x_m"][-1], replay["y_m"][-1]]))
    if not np.isfinite(errors).all():
        raise ValueError("Invalid endpoint")
    print(run.name, "host/enc", round(clock, 6), "mm", np.round(errors, 2))
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("--binary", default="build/replay_ground")
    parser.add_argument("--dx", type=float, default=.30, help="camera X minus route X, m")
    args = parser.parse_args()
    with open(args.manifest) as f:
        rows = list(csv.DictReader(f))
    gains = np.arange(1000, 1021) / 1000
    print("scales", gains)
    errors = np.array([screen(row, args, gains) for row in rows])
    routes = np.array([row["route"] for row in rows])
    print("mean mm", np.round(errors.mean(axis=0), 2))
    if len(set(routes)) > 1:
        for route in sorted(set(routes)):
            test = routes == route
            i = errors[~test].mean(axis=0).argmin()
            print("held out", route, "scale", gains[i], "baseline and trial mm",
                  errors[test, 0].mean(), errors[test, i].mean())
