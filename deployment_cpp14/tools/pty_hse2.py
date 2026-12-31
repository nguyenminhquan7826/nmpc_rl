"""Synthetic serial port, route A. No physical vehicle."""
import argparse
import csv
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
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",choices=("fixed","actor_adapt","critic_adapt","full_adapt"),default="fixed")
    parser.add_argument("--capture",action="store_true")
    args=parser.parse_args()
    mode,capture=args.mode,args.capture
    geometry=os.getenv("NMPC_HSE2_GEOMETRY")=="1"
    if geometry and (capture or os.getenv("NMPC_HSE2_CTE_X2")):
        parser.error("Geometry requires standard route A, not capture or CTE x2")
    if capture and (mode!="fixed" or os.getenv("NMPC_HSE2_CTE_X2")):
        parser.error("Capture requires standard Fixed A")
    if capture:
        os.environ.pop("NMPC_HSE2")
        os.environ.update(STATE_ESTIMATOR="ekf",NMPC_V111_SCALE="1.014")
    sys.path.insert(0, str(ROOT/"tests"))
    from test_tracking_pty import TrackingPTY
    (ROOT/"offline_validation").mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="hse2_",dir=ROOT/"offline_validation"))
    os.environ["STAGE31_OUT"] = str(out)
    print("Offline PTY",mode,"A",out,flush=True)
    try:
        TrackingPTY().free_running(False, rehearsal=True, velocity80=True, steering=True,
            ground=True, wide=True, yaw015=True, servo25=True, servo30=True,
            vmin025=True, vref010=True, full_route=True, vref020=True,
            mode=mode, stage31=True, vx030=True, figure_eight=True)

    except Exception:
        # Keep the original PTY failure. Recover diagnostics where possible.
        run = out/mode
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
        meta=dict(line.split("=",1) for line in (out/mode/"summary.txt").read_text().splitlines())
        if meta.get("hse2_geometry","off") != ("V1155C" if geometry else "off"):
            raise RuntimeError("incorrect geometry trial")
        if meta["mode"] != mode:
            raise RuntimeError("Incorrect controller mode")
        if meta.get("servo_mapping")!="V1155A" or meta["startup_servo_target"]!="72":
            raise RuntimeError("V1155A steering not active")
        with (out/mode/"tx.log").open() as stream:
            frames=[r for r in csv.reader(stream) if r and r[0]=="CTL"]
        if not frames or frames[-1][3]!="STOP" or any(
             r[3] in ("STOP","ARM") and (int(r[5])!=75 or float(r[4])!=0) for r in frames):
            raise RuntimeError("Invalid wire neutral")
        runs=[int(r[5]) for r in frames if r[3]=="RUN"]
        n=int(meta["startup_runs"])
        if n<2 or runs[:n]!=[73]+[72]*(n-1) or not all(46<=s<=105 for s in runs):
            raise RuntimeError("Invalid V1155A RUN sequence")
        limit=.10 if os.getenv("NMPC_HSE2_CTE_X2")=="1" else .05
        if float(meta["tracking_corridor_limit_m"]) != limit:
            raise RuntimeError("Incorrect tracking corridor")
    analyze(out/mode)
    if capture:
        run=out/mode
        if any((run/f).exists() for f in ('hse2.csv','shadow112.csv','shadow113.csv')):
            raise RuntimeError("concurrent filter")
        from single_hse2 import process
        process(run)
    else:
        audit(out/mode)

if __name__=="__main__":
    main()
