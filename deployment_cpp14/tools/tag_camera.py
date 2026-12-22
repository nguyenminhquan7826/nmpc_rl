"""Run from the AprilTag project's root. Preserve its YAML and calibration."""
import argparse
import csv
from ipaddress import IPv4Address
from pathlib import Path
import socket
import subprocess
import sys
import tempfile

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pi", type=IPv4Address, help="Pi IPv4 address")
    parser.add_argument("route", choices=list("ABCD"))
    parser.add_argument("--config", type=Path, default=Path("config/system_config.yaml"))
    parser.add_argument("--check", action="store_true", help="print configuration and exit")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    traj = cfg["trajectory"]
    folder = Path(traj["dir"])
    if folder.name not in ("csv", "csv_480x240") or any(traj.get("offset_xy_cm", [0, 0])):
        parser.error("Expected csv or csv_480x240 with zero trajectory offset")
    g = cfg["geometry"]
    if g["h_tag_cm"] != 0 or any(g["rear_axle_offset_cm"][k] != 0 for k in ("l_x", "l_y")):
        parser.error("Requires coplanar markers and the tag center as the vehicle reference")
    ref, = folder.glob(args.route + "_*.csv")
    with ref.open(encoding="utf-8-sig", newline="") as f:
        first = next(csv.DictReader(f))
    # One tag, body center. Never count a Kalman-only occlusion as a measurement.
    traj.update(start_pos_tol_cm=3.0, start_yaw_tol_deg=3.0)
    cfg["apriltag"]["target_tag_ids"] = [0]
    cfg["kalman_filter"]["max_occlusion_s"] = 0.0
    cfg["udp"].update(enabled=True, target_ip=str(args.pi), target_port=5005, format="binary")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
        udp.connect((str(args.pi), 5005))
        ip = udp.getsockname()[0]
    print(f"Camera start {ref}: X={first['x_m']} Y={first['y_m']} m")
    print(f"On Pi: export TAG_CAMERA_IP={ip} TAG_FRAME={folder.name}", flush=True)
    if args.check:
        return
    with tempfile.TemporaryDirectory() as temp:
        config = Path(temp) / "tag_run.yaml"
        config.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
        raise SystemExit(subprocess.call([sys.executable, "main.py", "--config", str(config),
                                         "--display", "--birdseye", "--traj", args.route]))


if __name__ == "__main__":
    main()
