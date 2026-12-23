"""Drive from a measured pose onto a stock route: join curve + rest of the route.

  python tools/join_route.py A check 2.66 1.03 136      # build and verify only
  python tools/join_route.py A fixed 2.66 1.03 136      # then run on the car
Pose is in Pi map coordinates: X m, Y m, yaw deg.
"""
import argparse
import csv
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFS = ROOT / "examples/compact_refs_420x240_footprint_extended/references"
STEP, SPEED = 0.01, 0.2
MAX_CURVATURE = 1.30  # 1/m, below the runner limit of 1.37


def quintic(p0, v0, a0, p1, v1, a1):
    d = p1 - p0 - v0 - a0 / 2
    v = v1 - v0 - a0
    a = a1 - a0
    return (p0, v0, a0 / 2, 10*d - 4*v + a/2, -15*d + 7*v - a, 6*d - 3*v + a/2)


def curve(pose, row, length):
    """Sample a quintic from pose (zero curvature) to a route row, or None."""
    x, y, h = pose
    g = float(row["psi_ref_rad"])
    k = float(row["kappa_1_per_m"])
    cx = quintic(x, length*math.cos(h), 0, float(row["X_ref_m"]),
                 length*math.cos(g), -k*length**2*math.sin(g))
    cy = quintic(y, length*math.sin(h), 0, float(row["Y_ref_m"]),
                 length*math.sin(g), k*length**2*math.cos(g))
    points = []
    for i in range(801):
        u = i / 800
        px, py = (sum(c*u**n for n, c in enumerate(q)) for q in (cx, cy))
        dx, dy = (sum(n*c*u**(n-1) for n, c in enumerate(q) if n) for q in (cx, cy))
        ax, ay = (sum(n*(n-1)*c*u**(n-2) for n, c in enumerate(q) if n > 1) for q in (cx, cy))
        speed = math.hypot(dx, dy)
        if speed < 1e-3:
            return None
        kappa = (dx*ay - dy*ax) / speed**3
        if not (.30 <= px <= 3.90 and .30 <= py <= 2.10 and abs(kappa) <= MAX_CURVATURE):
            return None
        points.append((px, py, math.atan2(dy, dx), kappa))
    return points


def build(route, pose):
    source, = REFS.glob(route + "_*.csv")
    with source.open() as f:
        rows = list(csv.DictReader(f))
    # Earliest merge point, so as little of the route as possible is skipped.
    for index in range(20, min(300, len(rows) - 100), 5):
        for tenth in range(3, 31):
            points = curve(pose, rows[index], tenth / 10)
            if points:
                break
        else:
            continue
        break
    else:
        raise SystemExit("No safe join from this pose (field or turning radius). Move the car.")

    # Resample the curve at about 1 cm, then append the untouched remainder.
    s = [0.]
    for a, b in zip(points, points[1:]):
        s.append(s[-1] + math.dist(a[:2], b[:2]))
    count = max(2, round(s[-1] / STEP))
    out, j = [], 0
    for i in range(count):
        target = s[-1] * i / count
        while s[j+1] < target:
            j += 1
        t = (target - s[j]) / (s[j+1] - s[j])
        a, b = points[j], points[j+1]
        turn = math.atan2(math.sin(b[2]-a[2]), math.cos(b[2]-a[2]))
        out.append((target, a[0] + t*(b[0]-a[0]), a[1] + t*(b[1]-a[1]),
                    a[2] + t*turn, a[3] + t*(b[3]-a[3])))
    offset = s[-1] - float(rows[index]["s_m"])
    for r in rows[index:]:
        out.append((float(r["s_m"]) + offset, float(r["X_ref_m"]), float(r["Y_ref_m"]),
                    float(r["psi_ref_rad"]), float(r["kappa_1_per_m"])))
    return out, float(rows[index]["s_m"]), s[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("route", choices=list("ABD"))
    parser.add_argument("mode", choices=["check", "fixed", "actor_adapt", "critic_adapt", "full_adapt"])
    parser.add_argument("x", type=float)
    parser.add_argument("y", type=float)
    parser.add_argument("yaw_deg", type=float)
    args = parser.parse_args()
    pose = (args.x, args.y, math.radians(args.yaw_deg))
    out, merge, join_length = build(args.route, pose)

    folder = ROOT / "hardware_runs/join_refs"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{args.route}_{args.x:.3f}_{args.y:.3f}_{args.yaw_deg:.1f}.csv"
    with path.open("w") as f:
        f.write("index,s_m,t_ref_s,vx_ref_mps,vy_ref_mps,psi_ref_rad,r_ref_radps,"
                "X_ref_m,Y_ref_m,kappa_1_per_m\n")
        for i, (s, x, y, psi, k) in enumerate(out):
            f.write(f"{i},{s:.10f},{s/SPEED:.10f},{SPEED},0,{psi:.10f},{SPEED*k:.10f},"
                    f"{x:.10f},{y:.10f},{k:.10f}\n")
    print(f"Join {args.route}: {join_length:.2f} m, meets the route at s={merge:.2f} m, "
          f"total {out[-1][0]:.2f} m, max curvature {max(abs(r[4]) for r in out):.2f} 1/m\n{path}",
          flush=True)
    if args.mode == "check":
        return

    model = {"fixed": "T02", "actor_adapt": "T02_train_actor",
             "critic_adapt": "T02_train_critic", "full_adapt": "T02_train_full"}[args.mode]
    env = dict(os.environ, START_POSE="reference", JOIN_REF=str(path),
               JOIN_X0=repr(args.x), JOIN_Y0=repr(args.y), JOIN_YAW0=repr(args.yaw_deg),
               STATE_ESTIMATOR=os.getenv("STATE_ESTIMATOR") or "cg")
    output = f"hardware_runs/join_{args.route}_{args.mode}_{__import__('time').strftime('%Y%m%d_%H%M%S')}"
    os.execvpe("bash", ["bash", str(ROOT / "tools/run_open_racing.sh"), args.mode,
                        f"models/{model}.model", output, "vx030", args.route], env)


if __name__ == "__main__":
    main()
