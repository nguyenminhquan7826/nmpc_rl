"""Manual CG initialization. Inputs are signed AprilTag ALIGN corrections."""
import argparse
import csv
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=list("ABCD"))
    parser.add_argument("mode", choices=["check", "fixed", "actor_adapt", "critic_adapt", "full_adapt"])
    parser.add_argument("corrections", type=float, nargs="*", help="AprilTag dX_cm dY_cm dYaw_deg")
    parser.add_argument("--ey", type=float, help="signed lateral cm, positive left, zero heading and along-track error")
    args = parser.parse_args()
    folder = ROOT / "examples/compact_refs_420x240_footprint_extended/references"
    ref, = folder.glob(args.route + "_*.csv")
    with ref.open() as f:
        row = next(csv.DictReader(f))
    yaw = float(row["psi_ref_rad"])
    if args.ey is not None and not args.corrections:
        dx, dy, angle = args.ey*math.sin(yaw), -args.ey*math.cos(yaw), 0.
    elif args.ey is None and len(args.corrections) == 3:
        dx, dy, angle = args.corrections
    else:
        parser.error("Enter dX_cm dY_cm dYaw_deg or --ey signed_cm")
    if not (math.hypot(dx, dy) <= 3 and abs(angle) <= 3):
        parser.error("Reposition the vehicle. Limit is 3 cm radial and 3 degrees.")
    x = float(row["X_ref_m"]) - dx/100
    y = float(row["Y_ref_m"]) - dy/100
    ey = dx*math.sin(yaw) - dy*math.cos(yaw)
    print(f"Manual {args.route} | X0={x:.5f} m Y0={y:.5f} m "
          f"yaw0={math.degrees(yaw)-angle:.3f} deg | ey={ey:+.2f} cm", flush=True)
    if args.mode == "check":
        return
    env = dict(os.environ, START_POSE="manual", START_DX_CM=str(dx), START_DY_CM=str(dy),
               START_DYAW_DEG=str(angle), STATE_ESTIMATOR=os.getenv("STATE_ESTIMATOR") or "cg")
    if env["STATE_ESTIMATOR"] not in ("cg", "ekf", "ekf-imu"):
        parser.error("Measured CG start requires cg, ekf or ekf-imu")
    cmd = ["run_figure_eight.sh"] if args.route == "A" else ["run_compact_route.sh", args.route]
    os.execvpe("bash", ["bash", str(ROOT / "tools" / cmd[0]), *cmd[1:], args.mode], env)


if __name__ == "__main__":
    main()
