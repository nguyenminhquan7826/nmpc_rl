"""Copy to the AprilTag project next to main.py. Display all signed corrections."""
import argparse
import math
import sys
import tempfile
from pathlib import Path

import yaml
import main as camera
from src.trajectory_overlay import TrajectoryOverlayManager


class PoseLogger(camera.AsyncCSVLogger):
    """main.py logs each filtered state immediately before the ALIGN callback."""
    def log(self, state, latency_ms):
        ManualAlignment.locked = (state.tag_id == 0 and state.tracking_valid
                                  and not state.occluded and abs(state.v_mps) < .01
                                  and abs(state.omega_radps) < .05)
        super().log(state, latency_ms)


class ManualAlignment(TrajectoryOverlayManager):
    locked = False
    absolute = False

    def check_start_pose(self, tag_id, x_cm, y_cm, yaw_rad):
        st = super().check_start_pose(tag_id, x_cm, y_cm, yaw_rad)
        if st is not None:
            status = "READY" if st.ready else "REPOSITION"
            st.message = (f"{status} | dX dY (cm) dYaw (deg): "
                          f"{st.dx_cm:+.2f} {st.dy_cm:+.2f} {st.yaw_err_deg:+.2f}")
            if self.absolute:
                if self.locked and st.ready:
                    st.message += (f" | CAMERA (m m deg) | {x_cm/100:.5f} {y_cm/100:.5f} "
                                   f"{math.degrees(yaw_rad):+.3f}")
                elif not self.locked:
                    st.ready = False
                    st.message = "WAIT: stop vehicle and lock tag 0"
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
    if any(cfg["trajectory"].get("offset_xy_cm", [0, 0])):
        parser.error("Use zero trajectory offset")
    ManualAlignment.absolute = Path(cfg["trajectory"].get("dir", "csv")).name == "csv_480x240"
    if ManualAlignment.absolute:
        if (cfg["arena"]["width_cm"], cfg["arena"]["height_cm"]) != (480, 240):
            parser.error("Expected a 480 x 240 cm camera frame")
        camera.AsyncCSVLogger = PoseLogger
    camera.TrajectoryOverlayManager = ManualAlignment
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "manual.yaml"
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        sys.argv = ["main.py", "--config", str(path), "--display", "--birdseye", "--traj", args.route]
        camera.main()
