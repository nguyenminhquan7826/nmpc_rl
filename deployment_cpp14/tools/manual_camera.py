"""Copy to the AprilTag project next to main.py. Display all signed corrections."""
import argparse
import sys
import tempfile
from pathlib import Path

import yaml
import main as camera
from src.trajectory_overlay import TrajectoryOverlayManager


class ManualAlignment(TrajectoryOverlayManager):
    def check_start_pose(self, *args, **kwargs):
        st = super().check_start_pose(*args, **kwargs)
        if st is not None:
            status = "READY" if st.ready else "REPOSITION"
            st.message = (f"{status} | dX dY (cm) dYaw (deg): "
                          f"{st.dx_cm:+.2f} {st.dy_cm:+.2f} {st.yaw_err_deg:+.2f}")
        return st


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=list("ABCD"))
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("config/system_config.yaml").read_text(encoding="utf-8"))
    cfg["udp"]["enabled"] = False
    cfg["apriltag"]["target_tag_ids"] = [0]
    cfg["trajectory"].update(start_pos_tol_cm=3., start_yaw_tol_deg=3.)
    cfg["kalman_filter"]["max_occlusion_s"] = 0.
    if any(cfg["geometry"]["rear_axle_offset_cm"].values()) or cfg["geometry"]["h_tag_cm"]:
        parser.error("Use the CG tag center and coplanar markers")
    camera.TrajectoryOverlayManager = ManualAlignment
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "manual.yaml"
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        sys.argv = ["main.py", "--config", str(path), "--display", "--birdseye", "--traj", args.route]
        camera.main()
