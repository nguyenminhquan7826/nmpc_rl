"""Run the four-mode evaluation for many noise types x held-out trajectories.

Each (trajectory, noise type) pair calls evaluate_controller_modes.py in a
separate process and writes to <output-root>/<trajectory>/<noise type>/.
Finished pairs (summary_by_mode.csv present) are skipped, so an interrupted
suite can be resumed with the same command. Per-step trajectory.csv files are
deleted after each run unless --keep-trajectories is given (they are large;
comparison/summary CSVs and plots are kept).

Example:
    python run_noise_suite.py --tracks A D --noise-types gaussian impulse
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

from state_noise_models import NOISE_TYPES

HERE = Path(__file__).resolve().parent
TRACKS = {  # key: (name, reference csv, max steps from validation_summary.csv)
    "A": ("A_figure_eight", "reference_cad/heldout/xref_A_figure_eight.csv", 4300),
    "B": ("B_hairpin_slalom", "reference_cad/heldout/xref_B_hairpin_slalom.csv", 5800),
    "C": ("C_open_racing", "reference_cad/heldout/xref_C_open_racing.csv", 6500),
    "D": ("D_spiral_slalom", "reference_cad/heldout/xref_D_spiral_slalom.csv", 4400),
}
DEFAULT_CHECKPOINT = "results_v20/eval_giun/checkpoint_best_frozen.npz"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--tracks", nargs="+", choices=sorted(TRACKS), default=sorted(TRACKS))
    ap.add_argument("--noise-types", nargs="+", choices=NOISE_TYPES, default=list(NOISE_TYPES))
    ap.add_argument("--noise-scale", type=float, default=1.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--sensor-seed", type=int, default=10000)
    ap.add_argument("--output-root", default="eval_noise_v20")
    ap.add_argument("--max-steps-factor", type=float, default=1.0,
                    help="Multiply the per-track max steps (e.g. 0.05 for a smoke test)")
    ap.add_argument("--keep-trajectories", action="store_true")
    args = ap.parse_args(argv)

    root = HERE / args.output_root
    jobs = [(t, n) for t in args.tracks for n in args.noise_types]
    print(f"{len(jobs)} runs: tracks={args.tracks} noise={args.noise_types} "
          f"scale={args.noise_scale} seeds={args.seeds}", flush=True)
    failed = []
    for i, (track, noise) in enumerate(jobs, 1):
        name, ref, steps = TRACKS[track]
        out = root / name / noise
        if (out / "summary_by_mode.csv").exists():
            print(f"[{i}/{len(jobs)}] skip {name}/{noise} (done)", flush=True)
            continue
        if out.exists():
            print(f"[{i}/{len(jobs)}] removing incomplete {out}", flush=True)
            shutil.rmtree(out)
        cmd = [sys.executable, str(HERE / "evaluate_controller_modes.py"),
               "--checkpoint", args.checkpoint, "--reference", ref,
               "--output", str(out),
               "--max-steps", str(max(1, int(round(steps * args.max_steps_factor)))),
               "--seeds", *map(str, args.seeds),
               "--actor-advantage-steps", "20", "--save-data",
               "--noise-type", noise, "--noise-scale", str(args.noise_scale),
               "--sensor-seed", str(args.sensor_seed)]
        print(f"[{i}/{len(jobs)}] run  {name}/{noise} ...", flush=True)
        start = time.time()
        log_dir = root / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        with open(log_dir / f"{name}__{noise}.log", "w", encoding="utf-8") as log:
            result = subprocess.run(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
        minutes = (time.time() - start) / 60
        if result.returncode != 0:
            print(f"[{i}/{len(jobs)}] FAILED {name}/{noise} (exit {result.returncode})", flush=True)
            failed.append(f"{name}/{noise}")
            continue
        if not args.keep_trajectories:
            for f in out.glob("seed_*/*/trajectory.csv"):
                f.unlink()
        print(f"[{i}/{len(jobs)}] done {name}/{noise} in {minutes:.1f} min", flush=True)
    print("Finished." if not failed else f"Finished with failures: {failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
