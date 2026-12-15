#!/usr/bin/env python3
"""Offline Stage32K. Reuse Stage32J reset_mapped with optional velocity observer.
The lateral-reset plant is a diagnostic surrogate, NOT a validated vehicle model.
No changes to existing C++ targets, hardware runner or constraints.
"""
import argparse, csv, json, math, shutil
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import calibrate_stage32 as cal
import stage32f_velocity_observer as obs
ROOT=Path(__file__).resolve().parents[1]
TARGET='route_controller_calibration_noise_parity'
MODELS=['Fixed','V20','H09','H07']

def generate(src):
    old='ensure(observer_beta == 1., "Clean parity experiment requires beta=1");'
    new='ensure(observer_beta > 0. && observer_beta <= 1., "Invalid observer beta");'
    if src.count(old)!=1 or 'parity_profile == 6' not in src or 'project_tracking_guess' not in src:
        raise ValueError('Expected installed Stage32J source')
    return src.replace(old,new,1)

def install(root):
    src=generate((root/'src/route_controller_calibration_combined_parity.cpp').read_text())
    dst=root/'src'/f'{TARGET}.cpp'; cm=root/'CMakeLists.txt'; c=cm.read_text()
    anchor='  target_link_libraries(route_controller_calibration_combined_parity PRIVATE fixed_nmpc online_ac reference_path hardware_control)'
    block=f'\n  add_executable({TARGET} src/{TARGET}.cpp)\n  target_link_libraries({TARGET} PRIVATE fixed_nmpc online_ac reference_path hardware_control)'
    if c.count(anchor)!=1: raise ValueError('Expected Stage32J CMake target')
    if dst.exists() and dst.read_text()!=src: raise ValueError('Refuse overwrite of differing source')
    if f'add_executable({TARGET} ' in c and block not in c: raise ValueError('Conflicting CMake target')
    dst.write_text(src)
    if block not in c: cm.write_text(c.replace(anchor,anchor+block,1))
    print('Installed',dst)

def read_csv(p):
    with p.open() as f:return list(csv.DictReader(f))

def run(a):
    base=a.source.resolve(); prior=a.parity.resolve(); out=a.output.resolve(); binary=a.binary.resolve()
    if binary.name!=TARGET or not binary.is_file(): raise ValueError('Build offline target first')
    if out.exists(): raise ValueError('Use new output directory')
    if len(set(a.seeds))!=len(a.seeds) or any(s<301 or s>=2**31-10000 for s in a.seeds):raise ValueError('Use new distinct seeds >=301')
    if len(set(a.noise))!=len(a.noise):raise ValueError('Duplicate noise')
    inp=base/'inputs/nominal'; ref=inp/'reference_open_racing.csv'; settings=inp/'scenarios/reference_open_racing_clean_201/settings.txt'
    config=cal.read_fields(settings,'NMPC_ROUTE_V1'); steps=int(config['max_steps'][0])
    if np.any(config['measurement_noise']!=0) or not np.array_equal(config['plant_model'],config['model']):raise ValueError('Expected clean nominal Stage32H inputs')
    old=read_csv(prior/'parity_summary.csv')
    if any(not any(r['profile']=='reset_mapped' and r['candidate']==n and r['pass']==r['guard']==r['budget60']=='1' for r in old) for n in MODELS):raise ValueError('Stage32J reset_mapped baseline not qualified')
    out.mkdir(parents=True); src=out/'inputs';src.mkdir();(src/'models').mkdir()
    shutil.copyfile(ref,src/ref.name)
    for n in MODELS:shutil.copyfile(inp/'models'/f'{n}.model',src/'models'/f'{n}.model')
    manifest=dict(adaptive_mode='full_adapt',refs={ref.name:cal.sha(ref)},scope='offline reset_mapped surrogate only',source=str(base),parity=str(prior),binary_sha256=cal.sha(binary),settings_sha256=cal.sha(settings),models={n:cal.sha(src/'models'/f'{n}.model') for n in MODELS},seeds=a.seeds,noise=a.noise,betas=[1.,.35])
    (src/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    def scenario(level,seed,original=False):
        d=dict(config,parity_profile=[6])
        if not original:
            eps,noise=cal.tapes(steps,seed,level);d.update(seed=[seed],epsilon=eps.ravel(),measurement_noise=noise.ravel())
        folder=src/'scenarios'/f'{ref.stem}_{level}_{seed}';folder.mkdir(parents=True)
        cal.write_fields(folder/'settings.txt','NMPC_ROUTE_V1',d)
    scenario('clean',201,True)
    for level in a.noise:
        for seed in a.seeds:scenario(level,seed)
    obs.TARGET=TARGET
    def invoke(folder,noise,seeds,betas):
        dest=out/folder
        obs.run(SimpleNamespace(source=src,output=dest,binary=binary,betas=betas,models=MODELS,noise=noise,seeds=seeds))
        return dest
    clean=invoke('clean',['clean'],[201],[1.])
    cols=['truth_0','truth_1','truth_2','truth_4','truth_5','state_0','a','steering','true_cte_m','solver_success']
    parity=[]
    for n in MODELS:
        x=np.genfromtxt(prior/f'reset_mapped_{n}'/'trace.csv',delimiter=',',names=True,ndmin=1)
        y=np.genfromtxt(clean/'runs'/f'{ref.stem}_clean_201_{n}_b1'/'trace.csv',delimiter=',',names=True,ndmin=1)
        ok=int(len(x)==len(y) and all(np.allclose(x[k],y[k],rtol=1e-9,atol=1e-10,equal_nan=True) for k in cols))
        parity.append(dict(candidate=n,clean_parity=ok)); print('Clean parity',n,ok,flush=True)
    cal.write_csv(out/'clean_parity.csv',parity)
    if not all(r['clean_parity'] for r in parity):raise RuntimeError('Clean parity failed; stop before noise trials')
    dest=invoke('noise',a.noise,a.seeds,[1.,.35]); rows=read_csv(dest/'runs.csv')
    def num(r,k):
        try:return float(r[k])
        except (KeyError,ValueError,TypeError):return math.nan
    for r in rows:
        trace=dest/'runs'/f"{ref.stem}_{r['noise']}_{r['seed']}_{r['candidate']}_b{float(r['beta']):g}"/'trace.csv'
        r.update(mapping_failures='',solver_failures='',retry_steps='',budget60=0,qualified=0)
        if trace.is_file():
            d=np.genfromtxt(trace,delimiter=',',names=True,ndmin=1)
            if len(d):
                r.update(mapping_failures=int(np.sum(d['mapping_ok']!=1)),solver_failures=int(np.sum(d['solver_ok_before_mapping']!=1)),retry_steps=int(np.sum(d['solver_attempts']>1)))
                r['budget60']=int(r['pass']=='1' and num(r,'solve_max_ms')<60)
                r['qualified']=int(r['pass']==r['guard']=='1' and r['budget60']==1 and num(r,'min_accel_margin')>=-1e-9 and r['mapping_failures']==r['solver_failures']==0)
    cal.write_csv(out/'runs.csv',rows)
    fixed={(r['noise'],r['seed'],r['beta']):r for r in rows if r['candidate']=='Fixed'}
    summary=[]
    for level in a.noise:
        for beta in (1.,.35):
            for n in MODELS:
                rr=[r for r in rows if r['noise']==level and float(r['beta'])==beta and r['candidate']==n]
                ok=[r for r in rr if r['pass']=='1']; qual=[r for r in rr if r['qualified']]
                pairs=[(r,fixed.get((r['noise'],r['seed'],r['beta']))) for r in qual]
                pairs=[(r,f) for r,f in pairs if f and f['qualified'] and num(f,'rmse_cte_mm')>1e-9]
                def avg(k):return float(np.mean([num(r,k) for r in ok])) if ok else ''
                def ext(k,fn):
                    vals=[num(r,k) for r in rr if math.isfinite(num(r,k))];return fn(vals) if vals else ''
                summary.append(dict(noise=level,beta=beta,candidate=n,runs=len(rr),passed=len(ok),guard_passed=sum(r['guard']=='1' for r in rr),budget_passed=sum(r['budget60'] for r in rr),qualified=len(qual),paired_qualified=len(pairs),mean_relative_rmse_qualified=float(np.mean([num(r,'rmse_cte_mm')/num(f,'rmse_cte_mm') for r,f in pairs])) if pairs else '',mean_rmse_completed_mm=avg('rmse_cte_mm'),mean_heading_completed_deg=avg('heading_rmse_deg'),mean_qr_step_rel_completed=avg('qr_mean_step_rel'),mean_p_step_rel_completed=avg('p_mean_step_rel'),worst_p_step_rel=ext('p_peak_step_rel',max),worst_margin=ext('min_accel_margin',min),worst_solve_ms=ext('solve_max_ms',max),mean_estimated_v_rmse_completed=avg('estimated_v_rmse')))
    cal.write_csv(out/'validation_summary.csv',summary)
    print('Saved:',out/'validation_summary.csv',flush=True)
    return 0

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    i=sub.add_parser('install');i.add_argument('--root',type=Path,default=ROOT)
    r=sub.add_parser('run');r.add_argument('--source',type=Path,required=True);r.add_argument('--parity',type=Path,required=True);r.add_argument('--output',type=Path,required=True);r.add_argument('--binary',type=Path,default=ROOT/'build'/TARGET);r.add_argument('--noise',nargs='+',choices=['medium','high','stress'],default=['medium','high']);r.add_argument('--seeds',nargs='+',type=int,default=[301,302]);a=p.parse_args()
    if a.cmd=='install':install(a.root.resolve());return 0
    return run(a)
if __name__=='__main__':raise SystemExit(main())
