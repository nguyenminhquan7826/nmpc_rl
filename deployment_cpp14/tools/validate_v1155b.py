"""Read-only HSE2 position calibration. Run on an unpacked hardware run and AprilTag CSV.
Example: python3 tools/validate_v1155b.py hardware_runs/V1155A_HSE2_A_fixed_... A_fixed_31.csv
No device access. stdout is JSON, --out writes a fresh CSV only.
"""
import argparse
import json
from pathlib import Path

import numpy as np

# Fitted on four 2026-12-30 A runs. Effective terms, not mechanical measurements.
SCALE = 0.97628
TURN_M = -0.02260
LEVER_M = 0.11


def corrected(position, yaw, scale=SCALE, turn=TURN_M):
    direction = np.exp(1j * yaw)
    rear = position - LEVER_M * direction
    return (position + (scale - 1) * (rear - rear[0])
            + turn * 1j * (direction[0] - direction))


def read(path):
    return np.genfromtxt(path, delimiter=',', names=True, encoding='utf8')


def compare(folder, camera, out=None, shift=0.):
    meta=dict(line.split('=',1) for line in (folder/'summary.txt').read_text().splitlines() if '=' in line)
    if meta.get('hse2_geometry','off') != 'off':
        raise ValueError('Live geometry already active; old shadow comparison would double-correct')
    h = read(folder/'hse2.csv')
    c = read(folder/'tracking_control.csv')
    a = read(camera)
    u, t = h['host_s'], a['time_s']
    valid = a['tracking_valid'] == 1
    yaw = np.unwrap(a['yaw_rad'])
    start, end = c['host_s'][[0, -1]]
    if not (np.all(np.diff(t)>0) and np.all(np.diff(u)>0) and np.all(np.diff(c['host_s'])>0)):
        raise ValueError('Nonmonotonic timestamps')
    anchor = t[valid & (a['v_mps'] > .09)][0] - start
    pairs = valid[2:] & valid[1:-1] & valid[:-2] & (t[2:] - t[:-2] < .32)
    if pairs.sum() < 100:
        raise ValueError('Too few continuous valid camera samples')

    def loss(offset):
        residual = yaw - np.interp(t-offset, u, h['yaw'])
        return np.mean(np.hypot((residual[2:]-residual[:-2])[pairs], .002))

    offset = min(anchor + np.arange(-.85, .851, .002), key=loss)
    if abs(offset-anchor) > .845:
        raise ValueError('Alignment outside search interval')
    q = t-offset-shift
    keep = valid & (q >= start) & (q <= end)
    if keep.sum() < 100 or np.ptp(q[keep]) < .85*(end-start):
        raise ValueError('Insufficient overlapping run')
    q = q[keep]
    tag = a['x_m'][keep]-.30 + 1j*a['y_m'][keep]
    pos = h['x'] + 1j*h['y']
    base = np.interp(q,u,pos)
    est = np.interp(q,u,corrected(pos,h['yaw']))
    scale_only = np.interp(q,u,corrected(pos,h['yaw'],turn=0))
    pi = np.interp(q,c['host_s'],c['cte'])*100
    progress = np.interp(q,c['host_s'],c['progress'])
    tag_cte = a['cte_cm'][keep]
    idx = np.argmax(abs(tag_cte))
    def rms(x):
        return float(np.sqrt(np.mean(abs(x)**2)))
    metrics = dict(samples=len(q), offset_s=offset+shift, pi_cte_cm=rms(pi),
                   tag_cte_cm=rms(tag_cte), xy_cm=100*rms(base-tag),
                   scale_only_cm=100*rms(scale_only-tag), shadow_xy_cm=100*rms(est-tag),
                   peak_s_m=progress[idx], peak_xy_cm=100*abs(base[idx]-tag[idx]),
                   end_xy_cm=100*abs(base[-1]-tag[-1]), shadow_end_xy_cm=100*abs(est[-1]-tag[-1]))
    if out:
        with open(out,'x') as f:
            np.savetxt(f,np.c_[q,progress,base.real,base.imag,est.real,est.imag,tag.real,tag.imag,pi,tag_cte],
                       delimiter=',',comments='',header='host_s,s_m,x,y,shadow_x,shadow_y,tag_x,tag_y,pi_cte_cm,tag_cte_cm')
    return metrics


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('camera',type=Path)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    print(json.dumps(compare(args.folder,args.camera,args.out),indent=2,allow_nan=False))
