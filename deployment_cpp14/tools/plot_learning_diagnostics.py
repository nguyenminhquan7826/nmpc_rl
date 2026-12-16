#!/usr/bin/env python3
"""Plot actual tracking weights and Actor diagnostics from one run directory.

No hardware access. Old logs remain usable; missing diagnostics are labelled,
not estimated by smoothing or fabricated. Requires matplotlib and numpy.
"""
import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STATE = ("vx", "vy", "psi", "r", "X", "Y")
INPUT = ("acceleration", "steering")


def read_rows(path):
    if not path.is_file():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def number(row, key):
    try:
        v = float(row[key])
        return v if math.isfinite(v) else math.nan
    except (KeyError, TypeError, ValueError):
        return math.nan


def col(rows, key):
    return np.asarray([number(r, key) for r in rows], dtype=float)


def fields(path):
    result = {}
    for line in path.read_text().splitlines()[1:]:
        k, n, *vals = line.split()
        if int(n) != len(vals):
            raise ValueError("Invalid model field: " + k)
        result[k] = np.asarray(vals, dtype=float)
    return result


def unavailable(ax, message):
    ax.text(.5, .5, message, ha="center", va="center",
            transform=ax.transAxes, color="0.4", fontsize=10)


def style(axes):
    for ax in axes:
        ax.grid(True, alpha=.25)
    axes[-1].set_xlabel("Path progress (m)")


def save(fig, path):
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("PLOT:", path)


def plot_run(run):
    run = Path(run)
    controls = read_rows(run / "tracking_control.csv")
    trans = read_rows(run / "tracking_transitions.csv")
    # Match acknowledged feedback to the proposal by command sequence and
    # encoder timestamp. Exclude failed/unacknowledged proposals.
    by_key = {(r.get("planned_seq"), r.get("enc_ms")): r
              for r in controls if number(r, "success") == 1}
    pairs = [(by_key.get((t.get("command_seq"), t.get("enc_before_ms"))), t)
             for t in trans]
    pairs = [(c,t) for c,t in pairs if c is not None and math.isfinite(number(c,"progress"))]
    c = [p[0] for p in pairs]
    t = [p[1] for p in pairs]
    x = col(c, "progress")
    if len(pairs) != len(trans):
        print(f"WARNING: matched {len(pairs)}/{len(trans)} feedback rows")
    summary = {}
    if (run/"summary.txt").is_file():
        summary = dict(line.split("=",1) for line in
                       (run/"summary.txt").read_text().splitlines() if "=" in line)
    mode = summary.get("mode", "unknown")
    title = mode.replace("_", " ").capitalize()
    subtitle = summary.get("state_source", "tracking") + " | " + summary.get("reason", "partial")
    # 1. Weights actually used by accepted tracking proposals.
    fig, axes = plt.subplots(3, 1, figsize=(13, 11), sharex=True)
    fig.suptitle(f"{title}: applied Q, R and Qf during online learning\n{subtitle}")
    for ax, prefix, labels, ylabel in zip(
            axes, ("Q","R","P"), (STATE,INPUT,STATE),
            ("Q diagonal","R diagonal","Qf applied")):
        for j, label in enumerate(labels):
            ax.plot(x, col(c, prefix+str(j)), lw=1, label=label)
        ax.set_ylabel(ylabel)
        if len(c):
            ax.legend(ncol=min(len(labels),3), loc="best")
        else:
            unavailable(ax, "No matched tracking feedback")
    style(axes)
    save(fig, run/"full_adapt_weights.png")

    # 2. Actual latent-mean output (not a moving average) and the advantages
    # used in gradient updates. Assign advantages to original transitions,
    # not to the later update position; unconsumed rollout entries stay NaN.
    fig, axes = plt.subplots(5, 1, figsize=(13, 14), sharex=True)
    fig.suptitle(f"{title}: exploration versus deterministic policy outputs\n{subtitle}")
    model = fields(run/"initial.model") if (run/"initial.model").is_file() else {}
    lo, hi = model.get("lower"), model.get("upper")
    for ax, key, j, label in zip(axes[:3], ("Q4","Q5","R1"), (4,5,7),
                                 ("QX","QY","R steering")):
        applied = col(c, key)
        mu = col(c, "actor_mu"+str(j))
        ax.plot(x, applied, color="tab:blue", alpha=.32, lw=.8, label="Sampled/applied" if mode!="fixed" else "Fixed/applied")
        if mode == "fixed":
            unavailable(ax, "Actor inactive in Fixed mode")
        elif lo is not None and hi is not None and np.any(np.isfinite(mu)):
            deterministic = lo[j]+.5*(hi[j]-lo[j])*(1+np.tanh(mu))
            ax.plot(x, deterministic, color="black", lw=1.8,
                    label="Deterministic at latent mean")
        else:
            unavailable(ax, "Latent mean not logged (legacy run or no feedback)")
        ax.set_ylabel(label)
        ax.legend(loc="best")
    adv = {}
    for row in trans:
        raw = row.get("actor_advantages","")
        if not raw:
            continue
        start = int(row["actor_advantage_first_transition"])
        vals = [float(v) for v in raw.split(";")]
        if len(vals) != int(row["batch_size"]):
            raise ValueError("Logged advantage count does not match batch_size")
        for j,v in enumerate(vals):
            if start+j in adv:
                raise ValueError("Duplicate advantage assignment")
            adv[start+j] = v
    a = np.asarray([adv.get(int(r["transition"]), np.nan) for r in t])
    axes[3].plot(x, col(t,"td"), lw=1, label="Pre-update TD")
    if np.any(np.isfinite(a)):
        axes[3].plot(x, a, "--", lw=1.3, label="Actor advantage (assigned to sampled action)")
    else:
        unavailable(axes[3], "No Actor advantages logged/used")
    axes[3].axhline(0, color="0.5", ls=":", lw=.8)
    axes[3].set_ylabel("TD / advantage")
    axes[3].legend(loc="best")
    steps = col(t,"actor_step_norm")
    if len(steps) and np.all(np.isfinite(steps)):
        axes[4].step(x, np.cumsum(steps), where="post", lw=1.5,
                     label="Cumulative update path length")
        axes[4].legend(loc="best")
    else:
        unavailable(axes[4], "No complete Actor update log")
    axes[4].set_ylabel("Actor update path")
    style(axes)
    save(fig, run/"actor_learning_diagnostics.png")
    print(f"Matched tracking transitions: {len(pairs)}; assigned advantages: {len(adv)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    if not args.run.is_dir():
        parser.error("Run directory not found")
    plot_run(args.run)


if __name__ == "__main__":
    main()
