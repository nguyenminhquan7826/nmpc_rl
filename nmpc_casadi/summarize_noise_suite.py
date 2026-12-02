"""Summarize run_noise_suite.py results and plot the noise models.

Reads <root>/<trajectory>/<noise>/comparison.csv and, if present, the clean
baseline <clean-root>/<trajectory>/comparison.csv. Writes into <root>/:
  noise_summary_long.csv     one row per trajectory x noise x mode (mean over seeds)
  noise_mean_cte_cm.csv      pivot: mean |CTE| in cm, rows=noise, cols=trajectory/mode
  noise_reached_end.csv      pivot: number of seeds that reached the end
  heatmap_mean_cte_<mode>.png
  noise_examples.png         time series of every noise model (X channel and psi)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from state_noise_models import NOISE_TYPES, StateNoiseSensor

MODES = ["fixed", "actor_adapt", "critic_adapt", "full_adapt"]


def collect(root, clean_root):
    frames = []
    for track_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        clean = clean_root / track_dir.name / "comparison.csv"
        if clean.exists():
            d = pd.read_csv(clean)
            d["noise_type"] = "clean"
            d["trajectory"] = track_dir.name
            frames.append(d)
        for noise_dir in sorted(p for p in track_dir.iterdir() if p.is_dir()):
            f = noise_dir / "comparison.csv"
            if not (noise_dir / "summary_by_mode.csv").exists() or not f.exists():
                continue
            d = pd.read_csv(f)
            d["noise_type"] = noise_dir.name
            d["trajectory"] = track_dir.name
            frames.append(d)
    if not frames:
        raise SystemExit(f"No finished results under {root}")
    return pd.concat(frames, ignore_index=True)


def summarize(data, root):
    data["reached_end"] = data["reached_end"].astype(bool)
    g = data.groupby(["trajectory", "noise_type", "mode"])
    long = g.agg(mean_cte_cm=("mean_cte_all_m", lambda s: 100 * s.mean()),
                 std_cte_cm=("mean_cte_all_m", lambda s: 100 * s.std()),
                 max_cte_cm=("max_cte_all_m", lambda s: 100 * s.mean()),
                 completion_pct=("completion_pct", "mean"),
                 solver_success_pct=("solver_success_pct", "mean"),
                 reached_end=("reached_end", "sum"),
                 runs=("seed", "count")).reset_index()
    order = ["clean"] + [n for n in NOISE_TYPES if n in set(long.noise_type)]
    long["noise_type"] = pd.Categorical(long.noise_type, order, ordered=True)
    long["mode"] = pd.Categorical(long["mode"], MODES, ordered=True)
    long = long.sort_values(["trajectory", "noise_type", "mode"])
    long.to_csv(root / "noise_summary_long.csv", index=False)
    cte = long.pivot_table(index="noise_type", columns=["trajectory", "mode"],
                           values="mean_cte_cm", observed=True).round(2)
    reach = long.pivot_table(index="noise_type", columns=["trajectory", "mode"],
                             values="reached_end", observed=True)
    cte.to_csv(root / "noise_mean_cte_cm.csv")
    reach.to_csv(root / "noise_reached_end.csv")
    return long, cte, reach


def plot_heatmaps(long, root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for mode in MODES:
        sub = long[long["mode"] == mode]
        if sub.empty:
            continue
        cte = sub.pivot_table(index="noise_type", columns="trajectory",
                              values="mean_cte_cm", observed=True)
        reach = sub.pivot_table(index="noise_type", columns="trajectory",
                                values="reached_end", observed=True)
        runs = sub.pivot_table(index="noise_type", columns="trajectory",
                               values="runs", observed=True)
        fig, ax = plt.subplots(figsize=(1.8 * cte.shape[1] + 3, 0.45 * cte.shape[0] + 2))
        im = ax.imshow(cte.values, cmap="viridis_r", aspect="auto")
        for i in range(cte.shape[0]):
            for j in range(cte.shape[1]):
                v = cte.values[i, j]
                if np.isfinite(v):
                    ok = f"{int(reach.values[i, j])}/{int(runs.values[i, j])}"
                    ax.text(j, i, f"{v:.2f}\n{ok}", ha="center", va="center",
                            fontsize=7, color="white" if v > np.nanmean(cte.values) else "black")
        ax.set_xticks(range(cte.shape[1]), cte.columns, rotation=15)
        ax.set_yticks(range(cte.shape[0]), cte.index)
        ax.set_title(f"{mode}: mean |CTE| (cm), reached end / runs")
        fig.colorbar(im, ax=ax, label="mean |CTE| (cm)")
        fig.tight_layout()
        fig.savefig(root / f"heatmap_mean_cte_{mode}.png", dpi=160)
        plt.close(fig)


def plot_noise_examples(root, scale=1.0, seconds=30.0):
    """Noise added to X (cm) and psi (deg) by each model on a straight path."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dt = 0.071
    steps = int(seconds / dt)
    t = np.arange(steps) * dt
    fig, axes = plt.subplots(len(NOISE_TYPES), 2, figsize=(12, 1.6 * len(NOISE_TYPES)),
                             sharex=True)
    for row, name in enumerate(NOISE_TYPES):
        sensor = StateNoiseSensor(name, seed=10000, scale=scale)
        noise = np.array([sensor.measure(np.array(
            [0.1, 0, 0.5 * np.sin(0.2 * k * dt), 0.1 * np.cos(0.2 * k * dt),
             0.1 * k * dt, 0.05 * np.sin(0.2 * k * dt)]), k)[1] for k in range(steps)])
        axes[row, 0].plot(t, 100 * noise[:, 4], lw=.7)
        axes[row, 1].plot(t, np.rad2deg(noise[:, 2]), lw=.7, color="tab:orange")
        axes[row, 0].set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8)
        for ax in axes[row]:
            ax.grid(alpha=.25)
            ax.tick_params(labelsize=7)
    axes[0, 0].set_title("Noise on X (cm)")
    axes[0, 1].set_title("Noise on psi (deg)")
    axes[-1, 0].set_xlabel("time (s)")
    axes[-1, 1].set_xlabel("time (s)")
    fig.suptitle(f"Measurement-noise models (scale = {scale}); vehicle at 0.1 m/s on a gentle curve")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(root / "noise_examples.png", dpi=160)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("eval_noise_v20"))
    ap.add_argument("--clean-root", type=Path, default=Path("eval_heldout_v20"))
    ap.add_argument("--noise-scale", type=float, default=1.0,
                    help="Scale used for noise_examples.png")
    ap.add_argument("--examples-only", action="store_true")
    args = ap.parse_args(argv)
    args.root.mkdir(parents=True, exist_ok=True)
    plot_noise_examples(args.root, args.noise_scale)
    if args.examples_only:
        print(f"Saved {args.root / 'noise_examples.png'}")
        return
    long, cte, reach = summarize(collect(args.root, args.clean_root), args.root)
    plot_heatmaps(long, args.root)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    for track in cte.columns.get_level_values(0).unique():
        print(f"\n=== {track}: mean |CTE| (cm) [number of seeds reaching the end] ===")
        c = cte[track]
        r = reach[track]
        print(c.round(2).astype(str).where(c.isna(), c.round(2).astype(str) + " [" +
              r.fillna(0).astype(int).astype(str) + "]").to_string())
    print(f"\nSaved tables and heatmaps in {args.root}")


if __name__ == "__main__":
    main()
