"""Synthetic serial port, fixed A. No physical vehicle."""
import os
import sys
import tempfile
from pathlib import Path
from check_v113 import ROOT, check
from audit_hse2 import audit

def main():
    os.chdir(ROOT)
    os.environ.pop("NMPC_V111_BIAS", None)
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", NMPC_PROFILE="V11",
                      STATE_ESTIMATOR="ekf", NMPC_V111_SCALE="1.014", NMPC_HSE2="shadow",
                      NMPC_V112_SHADOW="0.967", NMPC_V113_SHADOW="1",
                      HARDWARE_RUNNER=str(ROOT/"build/hardware_runner"))
    sys.path.insert(0, str(ROOT/"tests"))
    from test_tracking_pty import TrackingPTY
    (ROOT/"offline_validation").mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="hse2_",dir=ROOT/"offline_validation"))
    os.environ["STAGE31_OUT"] = str(out)
    print("Offline PTY fixed A",out,flush=True)
    try:
        TrackingPTY().free_running(False, rehearsal=True, velocity80=True, steering=True,
            ground=True, wide=True, yaw015=True, servo25=True, servo30=True,
            vmin025=True, vref010=True, full_route=True, vref020=True,
            mode="fixed", stage31=True, vx030=True, figure_eight=True)
        check(out/"fixed")
    except Exception:
        # Keep the original PTY failure. Recover diagnostics where possible.
        run = out/"fixed"
        if (run/"summary.txt").is_file():
            try:
                audit(run)
            except Exception as error:
                print("Partial PTY audit",error,flush=True)
        raise
    audit(out/"fixed")

if __name__=="__main__":
    main()
