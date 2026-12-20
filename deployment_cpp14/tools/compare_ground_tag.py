"""Compare replay_ground positions to a separately recorded AprilTag run."""
import argparse
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("camera", type=Path)
    parser.add_argument("estimates", type=Path, nargs="+")
    parser.add_argument("--lag", required=True, type=float, help="camera time minus Pi host time (s)")
    parser.add_argument("--stationary-until", required=True, type=float, help="camera time (s)")
    parser.add_argument("--window", nargs=2, required=True, type=float, metavar=("START", "END"))
    args = parser.parse_args()
    cam = np.genfromtxt(args.camera, delimiter=",", names=True)
    t = cam["time_s"]
    valid = ((cam["tracking_valid"] == 1) & np.isfinite(t) & np.isfinite(cam["x_m"])
             & np.isfinite(cam["y_m"]) & np.isfinite(cam["yaw_rad"]))
    initial = valid & (t < args.stationary_until)
    a, b = args.window
    mask = valid & (t > a) & (t < b)
    if (initial.sum() < 3 or mask.sum() < 3 or a < args.stationary_until
            or len(np.unique(cam["tag_id"][initial | mask])) != 1):
        parser.error("Supply a stationary segment and a later moving window for one tag")
    center = complex(np.median(cam["x_m"][initial]), np.median(cam["y_m"][initial]))
    yaw = np.median(np.unwrap(cam["yaw_rad"][initial]))
    target = cam["x_m"][mask] + 1j * cam["y_m"][mask] - center
    u = t[mask] - args.lag
    timeline = None
    print("file,n,rmse_xy_cm,mean_xy_cm,max_xy_cm")
    for file in args.estimates:
        data = np.genfromtxt(file, delimiter=",", names=True, ndmin=1)
        host = data["host_s"]
        if (len(host) < 2 or not np.isfinite(host).all() or np.any(np.diff(host) <= 0)
                or min(u) < host[0] or max(u) > host[-1]
                or (timeline is not None and not np.array_equal(timeline, host))):
            parser.error(f"{file} does not cover the window on the same increasing timeline")
        timeline = host
        xy = data["x_m"] + 1j * data["y_m"]
        aligned = (xy - xy[0]) * np.exp(1j * (yaw - data["yaw_rad"][0]))
        error = 100 * np.abs(np.interp(u, host, aligned) - target)
        if not np.isfinite(error).all():
            parser.error(f"Invalid coordinates in {file}")
        print(f"{file.name},{len(error)},{np.sqrt(np.mean(error**2)):.3f},"
              f"{error.mean():.3f},{error.max():.3f}")


if __name__ == "__main__":
    main()
