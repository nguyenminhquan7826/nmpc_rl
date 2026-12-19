#!/usr/bin/env python3
"""Offline screening using baseline-stage39-vx030 native noise-parity executable.
No UART access. Only .20 m/s references; does not approve a physical test.
"""
import argparse, csv, hashlib, math, subprocess, json
from pathlib import Path
import numpy as np
from generate_routes import BODY, W, H

MODES = ['fixed','actor_adapt','critic_adapt','full_adapt']
def read_fields(path, header):
    first,*lines=path.read_text().splitlines()
    if first!=header: raise ValueError('Invalid header '+str(path))
    d={}
    for line in lines:
        k,n,*v=line.split()
        if k in d or int(n)!=len(v): raise ValueError('Invalid field '+k)
        d[k]=np.array(list(map(float,v)))
    return d
def write_fields(path,fields):
    with path.open('x') as f:
        f.write('NMPC_ROUTE_V1\n')
        for k,v in fields.items():
            v=np.asarray(v).ravel()
            f.write(f'{k} {len(v)} '+' '.join(format(x,'.17g') for x in v)+'\n')
def run():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('binary','model','settings','references','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[301])
    p.add_argument('--noise',choices=['clean','high'],nargs='+',default=['clean','high'])
    a=p.parse_args()
    if a.binary.name!='route_controller_calibration_noise_parity':p.error('Use only offline noise-parity binary')
    if len(set(a.seeds))!=len(a.seeds) or not all(0<=s<2**31 for s in a.seeds):p.error('Invalid seeds')
    if len(set(a.noise))!=len(a.noise):p.error('Duplicate noise')
    d=read_fields(a.settings,'NMPC_HARDWARE_V1')
    m=read_fields(a.model,'AC_MODEL_V1')
    if d['N'][0]!=10 or not np.isclose(d['Ts'][0],.08) or not np.isclose(d['max_steering'][0],.39855286365003556):p.error('Expected original 80ms, N=10, steering config')
    # Mirror Stage39 vx030 speed020 x2 profile in the offline simulator.
    d['state_lower'][0]=.025;d['state_upper'][0]=.30
    d['max_speed']=[.24];d['input_lower'][0]=-4.;d['input_upper'][0]=4.
    d['du_lower']=[-.4,-.12];d['du_upper']=[.4,.12]
    d.update(max_steps=[1500],initial_vx=[.08],ey=[0],heading_rad=[0],tail_length=[.2],
             max_reference_speed=[.24],command_cap=[.1999],solver_penalty=[0],failure_penalty=[0],
             parity_profile=[6],observer_beta=[1],plant_model=d['model'].copy())
    refs=sorted(a.references.glob('[ABCD]_*.csv'))
    if len(refs)!=4:p.error('Expected exactly four routes')
    a.output.mkdir(parents=True,exist_ok=False)
    h=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
    (a.output/'manifest.json').write_text(json.dumps(dict(scope='offline simulated plant only',
      model_sha256=h(a.model),source_settings_sha256=h(a.settings),binary_sha256=h(a.binary),
      refs={r.name:h(r) for r in refs},seeds=a.seeds,noise=a.noise),indent=2)+'\n')
    rows=[]
    for seed in a.seeds:
      eps=np.random.default_rng(seed).standard_normal((1500,8))
      for noise in a.noise:
        z=np.random.default_rng(10000+seed).standard_normal((1501,6))
        std=np.array([0,0,0,0,0,0] if noise=='clean' else [.005,0,math.radians(.5),.01,.005,.005])
        e=z*std
        for j in (2,4,5):
            for k in range(1,len(e)):e[k,j]=.95*e[k-1,j]+math.sqrt(1-.95**2)*std[j]*z[k,j]
        d.update(seed=[seed],epsilon=eps.ravel(),measurement_noise=e.ravel())
        for ref in refs:
          r=np.genfromtxt(ref,delimiter=',',names=True)
          if not np.allclose(r['vx_ref_mps'],.2,atol=1e-9,rtol=0):p.error('Offline screen expects speed .20')
          for mode in MODES:
            mode_dir=a.output/f'{ref.stem}_{seed}_{noise}_{mode}';mode_dir.mkdir()
            cfg=mode_dir/'settings.txt';trace=mode_dir/'trace.csv'
            write_fields(cfg,d)
            with (mode_dir/'native.log').open('w') as log:
                rc=subprocess.run([str(a.binary.resolve()),str(a.model.resolve()),str(ref.resolve()),str(cfg.resolve()),str(trace.resolve()),mode],stdout=log,stderr=subprocess.STDOUT,timeout=180).returncode
            row=dict(route=ref.stem,mode=mode,seed=seed,noise=noise,exit_code=rc,reached_end=0,screen_ok=0)
            if trace.is_file() and trace.with_suffix('.csv.summary').is_file():
                t=np.genfromtxt(trace,delimiter=',',names=True,ndmin=1)
                s=read_fields(trace.with_suffix('.csv.summary'),'ROUTE_SUMMARY_V1')
                cte=np.abs(t['true_cte_m']);hdeg=np.degrees(np.abs(t['true_heading_rad']))
                cte_m=np.abs(t['cross_track_m']);hdeg_m=np.degrees(np.abs(t['e_psi']))
                row.update(reached_end=int(s['reached_end'][0]),rmse_cte_mm=float(np.sqrt(np.mean(cte**2))*1000),
                    max_cte_mm=float(max(cte.max(),cte_m.max())*1000),max_heading_deg=float(max(hdeg.max(),hdeg_m.max())),
                    failed_solves=int(np.sum(t['solver_success']!=1)),actor_updates=int(s['actor_updates'][0]),critic_updates=int(s['critic_updates'][0]))
                # True simulated footprint (no extra heading/pose reserve here:
                # geometry.csv accounts for that separate design budget).
                x=np.r_[t['truth_4'],t['truth_next_4']];y=np.r_[t['truth_5'],t['truth_next_5']]
                yaw=np.r_[t['truth_2'],t['truth_next_2']]
                cx=np.cos(yaw)[:,None];sy=np.sin(yaw)[:,None]
                xs=x[:,None]+cx*BODY[:,0]-sy*BODY[:,1]
                ys=y[:,None]+sy*BODY[:,0]+cx*BODY[:,1]
                row['sim_body_clearance_m']=float(min(xs.min(),W-xs.max(),ys.min(),H-ys.max()))
                row['screen_ok']=int(row['sim_body_clearance_m']>0 and rc==0 and row['reached_end']==1 and row['failed_solves']==0 and np.isfinite([*cte,*hdeg,*cte_m,*hdeg_m]).all() and row['max_cte_mm']<=50 and row['max_heading_deg']<=math.degrees(.15)
                    and (row['actor_updates']>0 if mode in ('actor_adapt','full_adapt') else row['actor_updates']==0)
                    and (row['critic_updates']==len(t) if mode in ('critic_adapt','full_adapt') else row['critic_updates']==0))
            rows.append(row); print(row,flush=True)
            with (a.output/'summary.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
    return 0 if all(r['screen_ok'] for r in rows) else 1
if __name__=='__main__':raise SystemExit(run())
