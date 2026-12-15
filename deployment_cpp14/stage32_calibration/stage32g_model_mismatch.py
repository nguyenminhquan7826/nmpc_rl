#!/usr/bin/env python3
"""Offline Stage32G: independent route/seeds and plant-only parameter mismatch.
Requires installed Stage32F and original calibrate_stage32.py in same directory.
Never runs hardware targets or modifies physical constraints.
"""
import argparse, csv, json, math, shutil
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import calibrate_stage32 as cal
import stage32f_velocity_observer as obs

ROOT=Path(__file__).resolve().parents[1]
TARGET='route_controller_calibration_mismatch'
PROFILES={'nominal':(1.,1.), 'drag_low':(.8,1.), 'drag_high':(1.2,1.),
          'stiffness_low':(1.,.8), 'stiffness_high':(1.,1.2)}
MODELS=['Fixed','V20','H09','H07']

def generate(src):
    def replace(a,b):
        nonlocal src
        if src.count(a)!=1: raise ValueError('Source anchor mismatch: '+a)
        src=src.replace(a,b,1)
    replace('    FixedNmpc solver(config, true);', '''    FixedNmpc solver(config, true);
    // Nominal controller and observer unchanged. Only simulated plant differs.
    auto plant_config = config;
    plant_config["model"] = field(config, "plant_model", 9);
    FixedNmpc plant(plant_config, true);''')
    replace('if (success) truth_next = solver.predict(truth, control);',
            'if (success) truth_next = plant.predict(truth, control);')
    return src

def install(root):
    orig=root/'src/route_controller_calibration_observer.cpp'
    dst=root/'src'/f'{TARGET}.cpp'; cm=root/'CMakeLists.txt'
    src=generate(orig.read_text()); c=cm.read_text()
    anchor='  target_link_libraries(route_controller_calibration_observer PRIVATE fixed_nmpc online_ac reference_path)'
    block=f'\n  add_executable({TARGET} src/{TARGET}.cpp)\n  target_link_libraries({TARGET} PRIVATE fixed_nmpc online_ac reference_path)'
    if c.count(anchor)!=1: raise ValueError('CMake anchor mismatch')
    if dst.exists() and dst.read_text()!=src: raise ValueError('Refusing overwrite of differing source')
    if f'add_executable({TARGET} ' in c and block not in c: raise ValueError('Conflicting target')
    dst.write_text(src)
    if block not in c: cm.write_text(c.replace(anchor,anchor+block,1))
    print('Installed',dst)

def run(a):
    source=a.source.resolve(); out=a.output.resolve(); run_dir=a.run_dir.resolve(); binary=a.binary.resolve()
    if out.exists(): raise ValueError('Use new output directory')
    if binary.name!=TARGET or not binary.is_file(): raise ValueError('Build mismatch target first')
    if len(set(a.seeds))!=len(a.seeds) or any(s<0 or s>=2**31-10000 for s in a.seeds): raise ValueError('Bad seeds')
    if len(set(a.betas))!=len(a.betas) or any(not 0<b<=1 for b in a.betas): raise ValueError('Bad beta list')
    old=json.loads((source/'manifest.json').read_text())
    if old['adaptive_mode']!='full_adapt': raise ValueError('Expected Stage32D full-adapt source')
    if set(a.seeds)&set(old['seeds']): raise ValueError('Use independent seeds')
    template=next(iter(sorted((source/'scenarios').glob('*/settings.txt'))))
    config=cal.read_fields(template,'NMPC_ROUTE_V1')
    m=cal.read_fields(run_dir/'initial.model','AC_MODEL_V1')
    effective=cal.read_fields(run_dir/'effective_settings.txt','NMPC_HARDWARE_V1')
    cal.verify_model(m,effective)
    for k,v in effective.items():
        if not np.array_equal(config[k],v): raise ValueError('Settings mismatch: '+k)
    nominal=config['model'].copy()
    expected={'Fixed':cal.BASE,'V20':cal.BASE,'H09':(.00025,5000,cal.GAMMA,.025),'H07':(.00025,2500,cal.GAMMA,.025)}
    models={name:source/'models'/f'{name}.model' for name in MODELS}
    for name,path in models.items():
        saved=cal.read_fields(path,'AC_MODEL_V1');want=cal.model_for(m,expected[name])
        if saved.keys()!=want.keys() or any(not np.array_equal(saved[k],want[k]) for k in want): raise ValueError('Model mismatch: '+name)
    ref=run_dir/'reference.csv'; ref_hash=cal.sha(ref)
    if ref_hash in old['refs'].values(): raise ValueError('Expected independent reference')
    if not 1000<=a.max_steps<=10000: raise ValueError('max_steps too small or too large for long route')
    out.mkdir(parents=True)
    manifest=dict(scope='offline plant-only drag/stiffness sensitivity; nominal solver/observer; not hardware approval',source=str(source),source_manifest_sha256=cal.sha(source/'manifest.json'),binary_sha256=cal.sha(binary),reference_sha256=ref_hash,template_sha256=cal.sha(template),models={n:cal.sha(p) for n,p in models.items()},seeds=a.seeds,betas=a.betas,noise=a.noise,max_steps=a.max_steps,profiles={})
    # Run with Stage32F's existing metrics/guards. Recreate only independent noise and plant inputs.
    obs.TARGET=TARGET
    all_rows=[];all_summaries=[]
    for profile in a.profiles:
        drag,stiff=PROFILES[profile]; plant=nominal.copy();plant[6]*=drag;plant[2:4]*=stiff
        manifest['profiles'][profile]={'drag_factor':drag,'stiffness_factor':stiff,'plant_model':plant.tolist(),'nominal_model':nominal.tolist()}
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        src=out/'inputs'/profile;src.mkdir(parents=True);(src/'models').mkdir()
        shutil.copyfile(ref,src/'reference_open_racing.csv')
        for name,path in models.items():shutil.copyfile(path,src/'models'/f'{name}.model')
        (src/'manifest.json').write_text(json.dumps({'adaptive_mode':'full_adapt','refs':{'reference_open_racing.csv':ref_hash}},indent=2)+'\n')
        for level in a.noise:
            for seed in a.seeds:
                eps,noise=cal.tapes(a.max_steps,seed,level)
                s=dict(config,max_steps=[a.max_steps],seed=[seed],epsilon=eps.ravel(),measurement_noise=noise.ravel(),plant_model=plant)
                folder=src/'scenarios'/f'reference_open_racing_{level}_{seed}';folder.mkdir(parents=True)
                cal.write_fields(folder/'settings.txt','NMPC_ROUTE_V1',s)
        dest=out/profile
        print('\n=== PLANT PROFILE:',profile,'===',flush=True)
        obs.run(SimpleNamespace(source=src,output=dest,binary=binary,betas=a.betas,models=MODELS,noise=a.noise,seeds=a.seeds))
        for file,rows in [('runs.csv',all_rows),('observer_summary.csv',all_summaries)]:
            with (dest/file).open() as f:
                rows.extend(dict(profile=profile,**r) for r in csv.DictReader(f))
        cal.write_csv(out/'runs.csv',all_rows);cal.write_csv(out/'profile_summary.csv',all_summaries)
    aggregate=[]; expected_count=len(a.profiles)*len(a.noise)*len(a.seeds)
    for beta in a.betas:
        for name in MODELS:
            rr=[r for r in all_rows if float(r['beta'])==beta and r['candidate']==name]
            ok=[r for r in rr if r['pass']=='1' and r['guard']=='1']
            def avg(k): return float(np.mean([float(r[k]) for r in ok])) if ok else ''
            def extreme(k,fn):
                vals=[float(r[k]) for r in rr if r.get(k) not in ('',None)]
                return fn(vals) if vals else ''
            aggregate.append(dict(candidate=name,beta=beta,runs=len(rr),passed=sum(r['pass']=='1' for r in rr),guard_passed=len(ok),eligible=int(len(rr)==expected_count and len(ok)==expected_count and all(float(r['min_accel_margin'])>=-1e-9 for r in ok)),mean_rmse_cte_mm=avg('rmse_cte_mm'),mean_heading_rmse_deg=avg('heading_rmse_deg'),mean_estimated_v_rmse=avg('estimated_v_rmse'),mean_qr_step_rel=avg('qr_mean_step_rel'),mean_p_step_rel=avg('p_mean_step_rel'),worst_p_step_rel=extreme('p_peak_step_rel',max),worst_margin=extreme('min_accel_margin',min),worst_true_v_max=extreme('true_v_max',max),worst_solve_ms=extreme('solve_max_ms',max)))
    cal.write_csv(out/'robust_summary.csv',aggregate)
    print('Saved:',out/'robust_summary.csv',flush=True)
    return 0 if any(r['eligible'] for r in aggregate if r['candidate']!='Fixed') else 2

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    i=sub.add_parser('install');i.add_argument('--root',type=Path,default=ROOT)
    r=sub.add_parser('run');r.add_argument('--source',type=Path,required=True);r.add_argument('--run-dir',type=Path,required=True);r.add_argument('--output',type=Path,required=True)
    r.add_argument('--binary',type=Path,default=ROOT/'build'/TARGET);r.add_argument('--profiles',nargs='+',choices=list(PROFILES),default=list(PROFILES));r.add_argument('--betas',nargs='+',type=float,default=[.35,.2]);r.add_argument('--noise',nargs='+',choices=list(cal.LEVELS),default=['high','stress']);r.add_argument('--seeds',nargs='+',type=int,default=[201,202,203]);r.add_argument('--max-steps',type=int,default=1500)
    a=p.parse_args()
    if a.cmd=='install':install(a.root.resolve());return 0
    if len(set(a.profiles))!=len(a.profiles) or len(set(a.noise))!=len(a.noise):p.error('Duplicate profile/noise')
    return run(a)
if __name__=='__main__':raise SystemExit(main())
