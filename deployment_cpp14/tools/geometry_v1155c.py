"""V11.5.5C offline replay for manual tag-origin HSE2 A runs. No actuator access."""
import argparse
import json
from pathlib import Path
import numpy as np
from validate_v1155b import corrected, read, compare

WHEELBASE = .250
DIAMETER = .065
TAG = .100  # forward of rear axle, on centreline
CG = .110   # model assumption, not a measured mass centre
SCALE = .97357684
TURN = -.02229945
NOMINAL = np.pi * DIAMETER * (13 / 38) / (11 * 4 * 19)

def project(h):
    yaw = h['yaw']
    pos = h['x'] + 1j*h['y']
    # Existing manual starts pass the tag centroid as the CG.
    base = pos + (CG-TAG)*np.exp(1j*yaw[0])
    return base, corrected(base,yaw,SCALE,0.), corrected(base,yaw,SCALE,TURN)

def analyze(folder, camera=None, out=None):
    meta = dict(row.split('=',1) for row in (folder/'summary.txt').read_text().splitlines() if '=' in row)
    if any(meta.get(k)!=v for k,v in dict(initial_pose_source='manual',state_estimator='hse2',
                                         ground_figure_eight='1',hse2_valid='1').items()):
        raise ValueError('Expected manual HSE2 figure eight')
    if meta.get('hse2_geometry','off') != 'off':
        raise ValueError('Live geometry already active; do not apply the calibration twice')
    h = read(folder/'hse2.csv')
    u = h['host_s']
    if len(u)<2 or not np.all(np.diff(u)>0) or np.any(np.diff(h['seq'])%2**32!=1):
        raise ValueError('Invalid timeline')
    base, scale, shadow = project(h)
    angles = np.arctan2(WHEELBASE*h['r'],h['v120'])
    if not np.isfinite(shadow).all():
        raise ValueError('Nonfinite pose')
    data = dict(mode=meta['mode'],reason=meta['reason'],rows=len(u),
                nominal_m_per_count=NOMINAL, candidate_encoder=.973*SCALE,
                peak_shadow_shift_cm=100*max(abs(shadow-base)))
    if camera:
        dt = compare(folder,camera)['offset_s']
        c = read(folder/'tracking_control.csv')
        a = read(camera)
        t = a['time_s']-dt
        k = (a['tracking_valid']==1)&(t>=max(u[0],c['host_s'][0]))&(t<=min(u[-1],c['host_s'][-1]))
        q = t[k]
        measured = a['x_m'][k]-.30+1j*a['y_m'][k]+(CG-TAG)*np.exp(1j*a['yaw_rad'][k])
        data.update(samples=len(q), offset_s=dt, max_valid_gap_s=max(np.diff(q)))
        for name,z in [('base',base),('scale',scale),('shadow',shadow)]:
            err=100*abs(np.interp(q,u,z)-measured)
            data[name+'_xy_rmse_cm']=np.sqrt(np.mean(err**2))
            data[name+'_last_xy_cm']=err[-1]
    if out:
        with Path(out).open('x') as f:
            np.savetxt(f,np.c_[u,base.real,base.imag,scale.real,scale.imag,shadow.real,shadow.imag,
                               h['yaw'],h['servo'],np.where(h['v120']>.14,np.degrees(angles),np.nan)],
                       delimiter=',',comments='',header='host_s,base_x,base_y,scale_x,scale_y,shadow_x,shadow_y,yaw,servo,effective_deg')
    return data

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('camera',nargs='?',type=Path)
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    print(json.dumps(analyze(args.folder,args.camera,args.out),indent=2,allow_nan=False))
