"""Synthetic serial port, fixed A. No physical vehicle."""
import os
import sys
import tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
from audit_hse2 import audit
from hse2_timing import analyze

def main():
    os.chdir(ROOT)
    for name in ("NMPC_V111_BIAS","NMPC_V111_SCALE","NMPC_V112_SHADOW","NMPC_V113_SHADOW"):
        os.environ.pop(name,None)
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", NMPC_PROFILE="V11",
                      STATE_ESTIMATOR="cg", NMPC_HSE2="control",
                      HARDWARE_RUNNER=str(ROOT/"build/hardware_runner"))
    capture=sys.argv[1:]==["--capture"]
    if capture:
        os.environ.pop("NMPC_HSE2")
        os.environ.update(STATE_ESTIMATOR="ekf",NMPC_V111_SCALE="1.014")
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

    except Exception:
        # Keep the original PTY failure. Recover diagnostics where possible.
        run = out/"fixed"
        if (run/"packet_times.csv").is_file():
            try:
                analyze(run)
            except Exception as error:
                print("Timing audit failed",error,flush=True)
        if not capture and (run/"summary.txt").is_file():
            try:
                audit(run)
            except Exception as error:
                print("Partial PTY audit",error,flush=True)
        raise
    if not capture:
        meta=dict(line.split("=",1) for line in (out/"fixed/summary.txt").read_text().splitlines())
        limit=.10 if os.getenv("NMPC_HSE2_CTE_X2")=="1" else .05
        if float(meta["tracking_corridor_limit_m"]) != limit:
            raise RuntimeError("Incorrect tracking corridor")
    analyze(out/"fixed")
    if capture:
        run=out/"fixed"
        if any((run/f).exists() for f in ('hse2.csv','shadow112.csv','shadow113.csv')):
            raise RuntimeError("concurrent filter")
        from single_hse2 import process
        process(run)
    else:
        audit(out/"fixed")

if __name__=="__main__":
    main()
