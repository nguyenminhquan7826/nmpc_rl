#!/usr/bin/env python3
"""Decode Stage16 MCU diagnostic RAM dump, captured with actuator power off."""
import argparse
import csv
import math
import statistics
import struct
from pathlib import Path

ROW = struct.Struct("<IIIiiffffiII")
CAP = 256
NAMES = ("marker", "timestamp_ms", "interval_ms", "total_ticks", "delta_ticks",
         "raw", "v20", "v40", "request", "pid_pwm", "valid_mask", "armed")
D = math.pi*.065*(13/38)/(11*4*19)

def decode(data, count):
    if len(data) != CAP*ROW.size:
        raise ValueError(f"expected {CAP*ROW.size} bytes, got {len(data)}")
    if not 0 < count < 2**32:
        raise ValueError("invalid trace_count")
    records = []
    for i in range(max(0,count-CAP),count):
        row = dict(zip(NAMES,ROW.unpack_from(data,(i%CAP)*ROW.size)))
        if row["marker"] != i+1:
            # A halt during the next overwrite can invalidate the oldest slot.
            if i==count-CAP and row["marker"] in (0,count+1):
                continue
            raise ValueError(f"unpublished/overwritten row {i+1}")
        records.append(row)
    return records

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dump",type=Path)
    p.add_argument("--count",type=int,required=True)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    rows=decode(a.dump.read_bytes(),a.count)
    if not rows:
        raise SystemExit("no complete samples")
    history=[]
    checked=0
    for r in rows:
        mask=r["valid_mask"]
        if mask & ~7 or mask in (2,4,5,6):
            raise ValueError("invalid validity mask")
        if r["armed"] or r["pid_pwm"] != 0 or r["request"] != 0:
            raise ValueError("not a disarmed zero-command capture")
        if mask&1:
            if r["interval_ms"]<=0:
                raise ValueError("zero raw interval")
            expected=r["delta_ticks"]*D/(r["interval_ms"]*.001)
            if not math.isclose(r["raw"],expected,abs_tol=2e-6):
                raise ValueError("raw count-speed mismatch")
            if history:
                prev=history[-1]
                dt=(r["timestamp_ms"]-prev["timestamp_ms"])&0xffffffff
                delta=(r["total_ticks"]-prev["total_ticks"])&0xffffffff
                if delta>=2**31: delta-=2**32
                if dt!=r["interval_ms"] or delta!=r["delta_ticks"]:
                    raise ValueError("inconsistent consecutive encoder samples")
            if 5<=r["interval_ms"]<=15:
                history=(history+[r])[-4:]
                for n,key,bit in ((2,"v20",2),(4,"v40",4)):
                    if len(history)>=n:
                        expected=sum(x["delta_ticks"] for x in history[-n:])*D/(sum(x["interval_ms"] for x in history[-n:])*.001)
                        if not mask&bit or not math.isclose(r[key],expected,abs_tol=2e-6):
                            raise ValueError(f"{key} window mismatch")
                        checked+=1
            else: history=[]
        else: history=[]
    if a.out:
        with a.out.open("x",newline="") as f:
            w=csv.DictWriter(f,fieldnames=NAMES)
            w.writeheader();w.writerows(rows)
    print(f"complete_rows={len(rows)} verified_windows={checked}")
    print(f"invalid_raw_samples={sum(not(r['valid_mask']&1) for r in rows)}")
    print(f"nonzero_encoder_samples={sum(bool(r['delta_ticks']) for r in rows)}")
    print("window,valid,mean,std,min,max")
    for key,bit in (("raw",1),("v20",2),("v40",4)):
        vs=[r[key] for r in rows if r["valid_mask"]&bit]
        if vs:
            print(f"{key},{len(vs)},{statistics.mean(vs):.9f},{statistics.pstdev(vs):.9f},{min(vs):.9f},{max(vs):.9f}")
        else: print(f"{key},0,NA,NA,NA,NA")
    print("Disarmed diagnostic data only; no physical PWM or closed-loop stability claim.")

if __name__=="__main__":
    main()
