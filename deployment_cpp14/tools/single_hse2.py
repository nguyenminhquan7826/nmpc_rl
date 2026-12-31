"""One raw input stream. No EKF-to-EKF feedback and no serial port."""
import bisect
import csv
import math
from pathlib import Path
import subprocess
import sys
from audit_hse2 import ROOT, replay, require

def settings():
    return tuple(map(float,subprocess.check_output(
        [ROOT/'build/hse2_replay','--calibration'],text=True).split()))

def synthetic(path, geometry=False):
    nominal,k,heading,lr=settings()
    with path.open() as f:
        pts=list(csv.DictReader(f))
    yaw=[float(pts[0]['psi_ref_rad'])]
    rear=[0.]
    for a,b in zip(pts,pts[1:]):
        dx=float(b['X_ref_m'])-float(a['X_ref_m'])
        dy=float(b['Y_ref_m'])-float(a['Y_ref_m'])
        h=yaw[-1]
        turn=2*math.atan2(dy*math.cos(h)-dx*math.sin(h),2*lr+dx*math.cos(h)+dy*math.sin(h))
        yaw.append(h+turn)
        rear.append(rear[-1]+dx*math.cos(h+turn/2)+dy*math.sin(h+turn/2))
    # Geometry trial: synthesize biased encoder travel from known rear travel
    # and body yaw. Pose truth and speed limits remain independent of HSE2.
    if geometry:
        rear=[(d+.02229945*(h-yaw[0]))/.97357684 for d,h in zip(rear,yaw)]
        require(all(b>a for a,b in zip(rear,rear[1:])), 'invalid inverse geometry')
    rows=[]
    truth=[]
    prev=yaw[0]
    prev_ticks=0
    for i in range(16+math.ceil(rear[-1]/.008)):
        s=min(rear[-1],max(0,i-15)*.008)
        j=max(0,min(len(rear)-2,bisect.bisect_right(rear,s)-1))
        alpha=(s-rear[j])/(rear[j+1]-rear[j])
        def interp(key):
            return (1-alpha)*float(pts[j][key])+alpha*float(pts[j+1][key])
        h=yaw[j]+alpha*(yaw[j+1]-yaw[j])
        truth.append((interp('X_ref_m'),interp('Y_ref_m'),h))
        ticks=round(s/(nominal*k))
        t=1000+40*i
        rows.append([i,t,t-2,ticks,int(i>15),(ticks-prev_ticks)*nominal/.04,
                     *truth[0][:2],yaw[0]+(h-yaw[0])/heading,(h-prev)/.04])
        prev,prev_ticks=h,ticks
    out=replay(rows,geometry=geometry)
    e=[math.hypot(x-a,y-b) for (x,y,*_), (a,b,h) in zip(out,truth)]
    # Time-aligned Euclidean error, stricter than distance to the polyline.
    print(path.stem,'geometry' if geometry else 'legacy',len(rows),'max position mm',round(max(e)*1000,3),
          'max yaw rad',round(max(abs(o[2]-p[2]) for o,p in zip(out,truth)),5))
    require(max(e)<.05 and max(abs(o[2]-p[2]) for o,p in zip(out,truth))<.15,'synthetic mismatch')

def process(folder):
    with (folder/'tracking_states.csv').open() as f:
        raw=[r for r in csv.DictReader(f) if r['accepted']=='1']
    require(len(raw)>1,'missing TEL2')
    # Only the initial raw XY anchors the pose. The replay never reads filtered XY or yaw.
    keys='packet_seq enc_ms imu_ms reported_ticks reported_pwm physical_vx raw_x raw_y raw_yaw raw_r'.split()
    result=replay([[a[k] for k in keys] for a in raw])
    target=folder/'hse2_offline.csv'
    with target.open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow('seq host_s enc_ms imu_ms x y yaw bias reject rest vx r vy'.split())
        for row,v in zip(raw,result):
            w.writerow([row[k] for k in ('packet_seq','host_s','enc_ms','imu_ms')]+v)
    print('HSE2 offline',target,len(result),'rows',sum(bool(r[4]) for r in result),'rows with rejection')

if __name__=='__main__':
    if len(sys.argv)==1:
        paths=sorted((ROOT/'examples/compact_refs_420x240_footprint_extended/references').glob('[ABCD]_*.csv'))
        require([p.name[0] for p in paths]==list('ABCD'),'missing references')
        for path in paths:
            synthetic(path)
    elif sys.argv[1:]==['--geometry']:
        (path,)=sorted((ROOT/'examples/compact_refs_420x240_footprint_extended/references').glob('A_*.csv'))
        synthetic(path,geometry=True)
    else:
        for name in sys.argv[1:]:
            process(Path(name))
