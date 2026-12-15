#!/usr/bin/env python3
"""Stage32: offline native NMPC calibration. No serial, no hardware_runner.
Reads Stage31 run artifacts; every trial starts from the same initial model.
"""
import argparse, csv, hashlib, json, math, os, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def read_fields(p,header):
    lines=Path(p).read_text().splitlines()
    if not lines or lines[0]!=header: raise ValueError(f'Invalid header: {p}')
    d={}
    for l in lines[1:]:
        k,n,*v=l.split()
        if k in d or int(n)!=len(v): raise ValueError(f'Invalid field: {k}')
        d[k]=np.array([float(x) for x in v])
    return d

def write_fields(p,header,d):
    with Path(p).open('w') as f:
        f.write(header+'\n')
        for k,v in d.items():
            v=np.asarray(v).ravel(); f.write(f'{k} {len(v)} '+' '.join(format(float(x),'.17g') for x in v)+'\n')

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write_csv(p,rows):
    if not rows: return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

GAMMA=.94**(.08/.071)
BASE=(.0005,50000.,.94,.1)
# One-factor screening plus combined candidate, not a factorial search.
CANDIDATES={'V20':BASE, 'C10000':(.0005,10000,.94,.1),
 'C5000':(.0005,5000,.94,.1),'C2500':(.0005,2500,.94,.1),
 'S075':(.0005,50000,.94,.075),'S050':(.0005,50000,.94,.05),'S025':(.0005,50000,.94,.025),
 'A025':(.00025,50000,.94,.1),'A010':(.0001,50000,.94,.1),
 'G090':(.0005,50000,.90,.1),'G092':(.0005,50000,.92,.1),'G0933':(.0005,50000,GAMMA,.1),
 'G096':(.0005,50000,.96,.1),'G097':(.0005,50000,.97,.1),
 'V21':(.00025,5000,GAMMA,.05)}
# Hypothetical noise levels, NOT identified sensor specifications.
# [vx, vy, yaw, yaw_rate, X, Y]; angle in rad, length in m.
LEVELS={'clean':[0,0,0,0,0,0], 'low':[.001,0,math.radians(.1),.002,.001,.001],
 'medium':[.003,0,math.radians(.3),.005,.003,.003],
 'high':[.005,0,math.radians(.5),.01,.005,.005], 'stress':[.01,0,math.radians(1),.02,.01,.01]}

def verify_model(m,s):
    checks={'fixed_q':[12,3,120,6,153.75,152.5],'fixed_r':[15,100],
            'fixed_qf':[24,6,240,12,307.5,305],'critic_p':[24,6,240,12,307.5,305],
            'gamma':[.94],'actor_lr':[.0005],'critic_rates':[25000,25000,5000,2500,200000,200000],
            'horizon':[20],'design':[0],'sigma_bounds':[.02,.3],'critic_mode':[0]}
    for k,v in checks.items():
        if k not in m or not np.array_equal(m[k],v): raise ValueError('Not expected V20 initial model: '+k)
    for k in ('W_mu','W_sigma'):
        if np.any(m[k]!=0): raise ValueError('Expected reset heads: '+k)
    if not np.allclose(.02+.28/(1+np.exp(-m['b_sigma'])),.1,rtol=0,atol=1e-12): raise ValueError('Initial sigma differs')
    for k,v in {'N':[10],'Ts':[.08],'state_lower':[.025], 'state_upper':[.24], 'max_speed':[.24], 'du_lower':[-.2,-.06], 'du_upper':[.2,.06]}.items():
        if not np.array_equal(s[k][:len(v)],v): raise ValueError('Expected effective Stage30C settings: '+k)

def model_for(m,params):
    a,c,g,sigma=params; d={k:v.copy() for k,v in m.items()}
    d['actor_lr']=np.array([a]);d['critic_rates']=m['critic_rates']*(c/BASE[1]);d['gamma']=np.array([g])
    lo,hi=m['sigma_bounds'];fraction=(sigma-lo)/(hi-lo)
    if not 0<fraction<1: raise ValueError('Sigma must lie strictly inside existing bounds')
    if sigma != BASE[3]: d['b_sigma']=np.full_like(m['b_sigma'],math.log(fraction/(1-fraction)))
    return d

def generate_reference(p,variant):
    # Independent 8m calibration route with alternating curvature and straight ends.
    # Analytic curvature profile integrated at ds=1cm; no physical route instructions.
    ds=.01;L=8.;s=np.linspace(0,L,801); k=np.zeros_like(s)
    mask=(s>=.7)&(s<=7.3);z=(s[mask]-.7)/6.6
    k[mask]=(0.85 if variant==0 else 1.10)*np.sin((4 if variant==0 else 6)*np.pi*z)*np.sin(np.pi*z)**2
    psi=np.r_[0.,np.cumsum((k[:-1]+k[1:])*.5*ds)]; mid=(psi[:-1]+psi[1:])*.5
    x=np.r_[0.,np.cumsum(ds*np.cos(mid))];y=np.r_[0.,np.cumsum(ds*np.sin(mid))]
    with Path(p).open('w',newline='') as f:
        w=csv.writer(f);w.writerow('index,s_m,t_ref_s,vx_ref_mps,vy_ref_mps,psi_ref_rad,r_ref_radps,X_ref_m,Y_ref_m,kappa_1_per_m'.split(','))
        w.writerows(zip(range(len(s)),s,s/.2,np.full_like(s,.2),np.zeros_like(s),psi,.2*k,x,y,k))

def tapes(steps,seed,level):
    # Separate random streams; common random numbers for every configuration.
    eps=np.random.default_rng(seed).standard_normal((steps,8))
    rng=np.random.default_rng(10000+seed); z=rng.standard_normal((steps+1,6))
    std=np.array(LEVELS[level]); noise=z*std
    # AR(1) heading and position error, stationary variance preserved; not calibrated drift.
    rho=.95
    for j in (2,4,5):
        for k in range(1,steps+1): noise[k,j]=rho*noise[k-1,j]+math.sqrt(1-rho*rho)*std[j]*z[k,j]
    return eps,noise

def rms(x):return float(np.sqrt(np.mean(np.asarray(x)**2)))
def metrics(p,m):
    # numpy genfromtxt preserves native header names and handles single-row files.
    d=np.genfromtxt(p,delimiter=',',names=True,encoding='utf-8',ndmin=1)
    if not len(d):raise ValueError('Empty trial trace')
    c=np.abs(d['true_cte_m']); h=d['true_heading_rad']; q=np.column_stack([d[f'q_{j}'] for j in range(6)]+[d[f'r_{j}'] for j in range(2)])
    pp=np.column_stack([d[f'p_{j}'] for j in range(6)])
    step_var=lambda x,nom: float(np.mean(np.abs(np.diff(x,axis=0)/nom))) if len(x)>1 else 0.
    return dict(steps=len(d),mean_cte_mm=float(c.mean()*1000),rmse_cte_mm=rms(c)*1000,
        p95_cte_mm=float(np.quantile(c,.95)*1000),max_cte_mm=float(c.max()*1000),
        heading_rmse_deg=math.degrees(rms(h)),heading_peak_deg=math.degrees(float(np.max(np.abs(h)))), measured_cte_peak_mm=float(np.max(np.abs(d['cross_track_m']))*1000), measured_heading_peak_deg=math.degrees(float(np.max(np.abs(d['e_psi'])))), du_delta_rms_deg=math.degrees(rms(d['du_delta'])),du_a_rms=rms(d['du_a']),
        mean_true_reward=float(d['true_reward'].mean()),total_true_reward=float(d['true_reward'].sum()),
        qr_mean_step_rel=step_var(q,np.r_[m['fixed_q'],m['fixed_r']]),p_mean_step_rel=step_var(pp,m['fixed_qf']),
        p_peak_step_rel=float(np.max(np.abs(np.diff(pp,axis=0)/m['fixed_qf']))) if len(pp)>1 else 0.,
        td_rms=rms(d['td']),actor_step_peak=float(np.max(np.abs(d['actor_param_step_norm']))),critic_step_peak=float(np.max(np.abs(d['critic_param_step_norm']))),solve_calls=int(d['solver_attempts'].sum()),failed_solves=int(np.sum(d['solver_success']!=1)),
        solve_p95_ms=float(np.quantile(d['solve_ms'],.95)),solve_max_ms=float(d['solve_ms'].max()),
        progress_m=float(d['true_progress_m'][-1]),finite_metrics=bool(np.isfinite(c).all() and np.isfinite(h).all() and np.isfinite(q).all() and np.isfinite(pp).all()))

def rank(rows,n_expected):
    fixed={(r['route'],r['noise'],r['seed']):r for r in rows if r['candidate']=='Fixed'}
    result=[]
    for name in dict.fromkeys(r['candidate'] for r in rows if r['candidate']!='Fixed'):
        rr=[r for r in rows if r['candidate']==name]; ok=[r for r in rr if r.get('pass')==1]
        pairs=[(r,fixed.get((r['route'],r['noise'],r['seed']))) for r in ok]
        pairs=[(r,b) for r,b in pairs if b and b.get('pass')==1 and b['rmse_cte_mm']>1e-9]
        avg=lambda k: float(np.mean([r[k] for r in ok])) if ok else float('inf')
        result.append(dict(candidate=name,runs=len(rr),passed=len(ok),expected=n_expected,
          eligible=int(len(ok)==n_expected and len(pairs)==n_expected and all(r.get('screen_guard_ok')==1 for r in ok)),paired_runs=len(pairs),guard_passed=sum(r.get('screen_guard_ok')==1 for r in ok),
          mean_relative_rmse=float(np.mean([r['rmse_cte_mm']/b['rmse_cte_mm'] for r,b in pairs])) if pairs else float('inf'),
          mean_rmse_cte_mm=avg('rmse_cte_mm'),worst_cte_mm=max((r['max_cte_mm'] for r in ok),default=float('inf')),
          mean_heading_rmse_deg=avg('heading_rmse_deg'),mean_du_delta_rms_deg=avg('du_delta_rms_deg'),
          mean_du_a_rms=avg('du_a_rms'),mean_qr_step_rel=avg('qr_mean_step_rel'),mean_p_step_rel=avg('p_mean_step_rel'),
          worst_p_step_rel=max((r['p_peak_step_rel'] for r in ok),default=float('inf')),mean_true_reward=avg('mean_true_reward')))
    # Failed/incomplete runs cannot win. RMSE primary; heading and slew secondary.
    result.sort(key=lambda r:(-r['eligible'],-r['passed'],r['mean_relative_rmse'],r['mean_heading_rmse_deg'],r['mean_du_delta_rms_deg']))
    for i,r in enumerate(result,1):r['rank']=i
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True,help='Stage31C run dir with initial.model and effective_settings.txt')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--binary',type=Path,default=ROOT/'build/route_controller_calibration')
    p.add_argument('--profile',choices=['smoke','screen','validate'],default='smoke');p.add_argument('--adaptive-mode',choices=['actor_adapt','critic_adapt','full_adapt'],default='full_adapt');p.add_argument('--reference',type=Path,action='append',help='Custom calibration/validation route; can repeat')
    p.add_argument('--candidates',nargs='+',choices=list(CANDIDATES));p.add_argument('--seeds',nargs='+',type=int);p.add_argument('--noise',nargs='+',choices=list(LEVELS));p.add_argument('--max-steps',type=int,default=900)
    p.add_argument('--ey',type=float,default=0.0);p.add_argument('--heading-deg',type=float,default=0.0);p.add_argument('--initial-vx',type=float,default=.08);p.add_argument('--timeout',type=float,default=180);a=p.parse_args()
    if not a.binary.is_file() or a.binary.name!='route_controller_calibration':p.error('Build dedicated route_controller_calibration first')
    if a.output.exists():p.error('Output must be a new directory')
    if not 1<=a.max_steps<=10000 or not .025<=a.initial_vx<=.1999 or not math.isfinite(a.ey) or not math.isfinite(a.heading_deg) or not a.timeout>0:p.error('Invalid trial parameters')
    modelp=a.run_dir/'initial.model';settingsp=a.run_dir/'effective_settings.txt';m=read_fields(modelp,'AC_MODEL_V1');s=read_fields(settingsp,'NMPC_HARDWARE_V1');verify_model(m,s)
    candidates=a.candidates or (['V20','V21'] if a.profile=='smoke' else list(CANDIDATES) if a.profile=='screen' else ['V20','V21'])
    if 'V20' not in candidates:candidates=['V20']+candidates
    seeds=a.seeds or ([0] if a.profile=='smoke' else [0,1] if a.profile=='screen' else [101,102,103,104,105]);levels=a.noise or (['clean','medium'] if a.profile!='validate' else ['low','medium','high'])
    if len(set(candidates))!=len(candidates) or len(set(seeds))!=len(seeds) or len(set(levels))!=len(levels) or any(not 0<=z<2**31 for z in seeds):p.error('Duplicate candidates/seeds/noise or invalid seed')
    out=a.output.resolve();out.mkdir(parents=True);(out/'models').mkdir();(out/'scenarios').mkdir();(out/'runs').mkdir()
    refs=[]
    if a.reference:
        for i,r in enumerate(a.reference):
            dest=out/f'reference_{i}.csv';dest.write_bytes(r.read_bytes());refs.append(dest)
    else:
        dest=out/'reference_calibration.csv';generate_reference(dest,1 if a.profile=='validate' else 0);refs=[dest]
    for name in ['Fixed']+candidates:write_fields(out/'models'/f'{name}.model','AC_MODEL_V1',m if name=='Fixed' else model_for(m,CANDIDATES[name]))
    manifest=dict(scope='offline RK4 simulated plant; measured state drives NMPC/RL; true plant scores tracking; no serial/PID/servo/physical noise certification',profile=a.profile,adaptive_mode=a.adaptive_mode,model_sha256=sha(modelp),settings_sha256=sha(settingsp),binary_sha256=sha(a.binary),refs={r.name:sha(r) for r in refs},candidates={c:CANDIDATES[c] for c in candidates},seeds=seeds,noise_std={l:LEVELS[l] for l in levels},position_heading_ar1=.95,max_steps=a.max_steps,ey=a.ey,heading_deg=a.heading_deg,initial_vx=a.initial_vx,command_cap=.1999,offline_screen_guard={'true_and_measured_cte_mm':50,'true_and_measured_heading_rad':.15},rank_rule='all runs complete without final solve failure, pass offline CTE/heading screening thresholds and paired Fixed success; mean RMSE ratio, then heading RMSE then steering increment RMS; no cross-gamma discounted return comparison')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');rows=[]; n_expected=len(refs)*len(seeds)*len(levels);total=n_expected*(len(candidates)+1)
    for ref in refs:
      for level in levels:
       for seed in seeds:
        scenario=f'{ref.stem}_{level}_{seed}';sd=out/'scenarios'/scenario;sd.mkdir();eps,noise=tapes(a.max_steps,seed,level)
        np.savez_compressed(sd/'tapes.npz',epsilon=eps,measurement_noise=noise)
        settings=dict(s,max_steps=[a.max_steps],seed=[seed],ey=[a.ey],heading_rad=[math.radians(a.heading_deg)],tail_length=[.2],max_reference_speed=s['max_speed'],solver_penalty=[0],failure_penalty=[0],epsilon=eps.ravel(),measurement_noise=noise.ravel(),initial_vx=[a.initial_vx],command_cap=[.1999])
        sp=sd/'settings.txt';write_fields(sp,'NMPC_ROUTE_V1',settings)
        for name in ['Fixed']+candidates:
          dest=out/'runs'/f'{scenario}_{name}';dest.mkdir();trace=dest/'trace.csv';mp=out/'models'/f'{name}.model';mode='fixed' if name=='Fixed' else a.adaptive_mode;params=BASE if name=='Fixed' else CANDIDATES[name]
          row=dict(candidate=name,mode=mode,route=ref.name,noise=level,seed=seed,actor_lr=params[0],critic_lr=params[1],gamma=params[2],sigma_initial=params[3],**{'pass':0});start=time.monotonic()
          try:
            with (dest/'native.log').open('w') as log: proc=subprocess.run([str(a.binary.resolve()),str(mp),str(ref),str(sp),str(trace),mode],stdout=log,stderr=subprocess.STDOUT,timeout=a.timeout)
            row['exit_code']=proc.returncode
            if trace.exists() and Path(str(trace)+'.summary').exists():
                ns=read_fields(str(trace)+'.summary','ROUTE_SUMMARY_V1');row.update(metrics(trace,m));row.update(reached_end=int(ns['reached_end'][0]),actor_updates=int(ns['actor_updates'][0]),critic_updates=int(ns['critic_updates'][0]),completion_pct=float(ns['completion_pct'][0]))
                row['pass']=int(proc.returncode==0 and row['reached_end']==1 and row['failed_solves']==0 and row['finite_metrics'])
                row['screen_guard_ok']=int(row['pass'] and max(row['max_cte_mm'],row['measured_cte_peak_mm'])<=50 and max(row['heading_peak_deg'],row['measured_heading_peak_deg'])<=math.degrees(.15))
                row['reason']='completed' if row['pass'] else 'incomplete_or_solver_failure'
            else:row['reason']='native_error_no_trace'
          except (subprocess.TimeoutExpired,ValueError,OSError,KeyError,IndexError) as e:row['reason']=type(e).__name__+': '+str(e)
          row['elapsed_s']=round(time.monotonic()-start,3);rows.append(row);write_csv(out/'runs.csv',rows);write_csv(out/'ranking.csv',rank(rows,n_expected))
          print(f'[{len(rows)}/{total}] {scenario} {name}: pass={row["pass"]}, RMSE={row.get("rmse_cte_mm","NA")}, {row["reason"]}',flush=True)
    ranking=rank(rows,n_expected);print('\nRanking (eligible only for shortlist):',flush=True)
    for r in ranking[:10]:print(r['candidate'],f'{r["passed"]}/{r["expected"]}',r['mean_relative_rmse'], 'ELIGIBLE' if r['eligible'] else 'INELIGIBLE',flush=True)
    # Candidate models are offline test inputs, not hardware-approved artifacts.
    return 0 if any(r['eligible'] for r in ranking) else 2

if __name__=='__main__':raise SystemExit(main())
