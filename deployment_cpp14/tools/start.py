"""Manual CG initialization. Inputs are signed AprilTag ALIGN corrections."""
import argparse
import csv
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def camera_pose(x, y, yaw_deg):
    # JSON syntax is also valid YAML. Keep the Pi wrapper dependency-free.
    frame = json.loads((ROOT / "config/camera_frame.yaml").read_text())
    tx, ty = frame["camera_origin_of_route_m"]
    rotation = frame["camera_to_route_deg"]
    alpha = math.radians(rotation)
    dx, dy = x - tx, y - ty
    return (dx * math.cos(alpha) - dy * math.sin(alpha),
            dx * math.sin(alpha) + dy * math.cos(alpha),
            yaw_deg + rotation + frame["extra_yaw_deg"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", action="store_true", help="absolute camera X_m Y_m yaw_deg")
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
    if args.camera:
        if args.ey is not None or len(args.corrections) != 3 or not all(map(math.isfinite, args.corrections)):
            parser.error("Expected finite X_m Y_m yaw_deg")
        if os.getenv("JOIN_REF"):
            parser.error("Absolute pose requires the original route. Unset JOIN_REF.")
        cx, cy, heading = args.corrections
        if not (0 <= cx <= 4.8 and 0 <= cy <= 2.4 and -360 <= heading <= 360):
            parser.error("Expected camera coordinates in metres and heading in degrees")
        px, py, body = camera_pose(cx, cy, heading)
        dx = 100 * (float(row["X_ref_m"]) - px)
        dy = 100 * (float(row["Y_ref_m"]) - py)
        angle = math.remainder(math.degrees(yaw) - body, 360)
        print(f"Camera (m, deg): {cx:.5f} {cy:.5f} {heading:.3f}")
        print(f"Route start (m, deg): {row['X_ref_m']} {row['Y_ref_m']} {math.degrees(yaw):.3f}")
        print(f"Reference minus vehicle: {dx:+.3f} cm {dy:+.3f} cm {angle:+.3f} deg | "
              f"distance {math.hypot(dx, dy):.3f} cm", flush=True)
    elif args.ey is not None and not args.corrections:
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
    env.pop("CAMERA_POSE_ROW", None)
    if args.camera:
        env["STATE_ESTIMATOR"] = "ekf"
        env["CAMERA_POSE_ROW"] = ",".join(map(str, (
            args.route, args.mode, cx, cy, heading, x, y, math.degrees(yaw)-angle, dx, dy, angle)))
    if env["STATE_ESTIMATOR"] not in ("cg", "ekf", "ekf-imu"):
        parser.error("Measured CG start requires cg, ekf or ekf-imu")
    cmd = ["run_figure_eight.sh"] if args.route == "A" else ["run_compact_route.sh", args.route]
    os.execvpe("bash", ["bash", str(ROOT / "tools" / cmd[0]), *cmd[1:], args.mode], env)


if __name__ == "__main__":
    main()
