"""Offline fixed A-D PTY and independent replay. No physical serial port."""
import csv
import io
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REPLAY = os.getenv("REPLAY_GROUND", str(ROOT / "build/replay_ground"))


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def check(run):
    summary = dict(line.split("=", 1) for line in
                   (run / "summary.txt").read_text().splitlines() if "=" in line)
    for key, value in dict(reason="completed", route_goal_reached="1",
                           tracking_missed_slots="0", stop_ack="1", shadow112_valid="1",
                           shadow113_valid="1", shadow113_control="0").items():
        require(summary.get(key) == value, f"{run}: {key}={summary.get(key)}")
    for name, args in [("tracking_states", ["1.014"]),
                       ("shadow112", ["1.014", "0.967", "adaptive"]),
                       ("shadow113", ["1.013", "0.973", "geometry"])]:
        result = subprocess.check_output([REPLAY, str(run), "ekf", *args], text=True)
        expected = list(csv.DictReader(io.StringIO(result)))
        with (run / (name + ".csv")).open() as stream:
            rows = list(csv.DictReader(stream))
        main = name == "tracking_states"
        if main:
            rows = [r for r in rows if r["accepted"] == "1"]
        require(len(rows) == len(expected) == int(summary["shadow113_rows"]) > 0,
                f"{name}: incomplete sample set")
        fields = ["physical_x", "physical_y", "physical_yaw"] if main else ["x_m", "y_m", "yaw_rad"]
        for idx, (row, ref) in enumerate(zip(rows, expected)):
            require(row["packet_seq" if main else "seq"] == ref["packet_seq"]
                    and row["enc_ms"] == ref["enc_ms"], f"{name}: packet {idx}")
            for key, field in zip(fields, ["x_m", "y_m", "yaw_rad"]):
                require(abs(float(row[key])-float(ref[field])) < 1e-7,
                        f"{name}: {key} at {idx}")
            if name == "shadow113" and idx:
                require(all(math.isfinite(float(row[k])) for k in
                            ("dt_encoder_s", "dt_imu_s", "dt_host_s", "travel_m")),
                        f"invalid diagnostics at {idx}")
    print(f"PASS {run}: {len(rows)} accepted samples, all three estimates match replay")


def main():
    if len(sys.argv) > 1:
        for run in sys.argv[1:]:
            check(Path(run))
        return
    os.chdir(ROOT)
    os.environ.pop("NMPC_V111_BIAS", None)
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", NMPC_PROFILE="V11",
                      STATE_ESTIMATOR="ekf", NMPC_V111_SCALE="1.014",
                      NMPC_V112_SHADOW="0.967", NMPC_V113_SHADOW="1")
    os.environ.setdefault("HARDWARE_RUNNER", str(ROOT / "build/hardware_runner"))
    sys.path.insert(0, str(ROOT / "tests"))
    from test_tracking_pty import TrackingPTY
    (ROOT / "offline_validation").mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="v113_", dir=str(ROOT / "offline_validation")))
    os.environ["STAGE31_OUT"] = str(out)
    for route in "ABCD":
        print("Offline PTY fixed", route, flush=True)
        flags = dict(figure_eight=True) if route == "A" else dict(compact_route=route)
        TrackingPTY().free_running(False, rehearsal=True, velocity80=True, steering=True,
            ground=True, wide=True, yaw015=True, servo25=True, servo30=True,
            vmin025=True, vref010=True, full_route=True, vref020=True,
            mode="fixed", stage31=True, vx030=True, **flags)
        check(out / ("" if route == "A" else route) / "fixed")
    print("V11.3 fixed A-D PASS")


if __name__ == "__main__":
    main()
