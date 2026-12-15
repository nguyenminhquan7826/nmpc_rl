#!/usr/bin/env python3
"""Stage32F: offline-only observer A/B replay of saved Stage32D scenarios.
Put this file in deployment_cpp14/stage32_calibration/.
No changes to hardware_runner, solver library, firmware or physical limits.
"""
import argparse, csv, json, math, shutil, subprocess, time
from pathlib import Path
import numpy as np
import calibrate_stage32 as cal

ROOT=Path(__file__).resolve().parents[1]
TARGET='route_controller_calibration_observer'

def generate(src):
    def replace(a,b):
        nonlocal src
        if src.count(a)!=1: raise ValueError('Source anchor mismatch: '+a)
        src=src.replace(a,b,1)
    replace('    auto measure = [&](const std::vector<double> &truth, int k) {', '''    const double observer_beta = scalar(config, "observer_beta");
    ensure(observer_beta > 0 && observer_beta <= 1, "Invalid observer beta");
    auto measure = [&](const std::vector<double> &truth, int k, double prior_vx) {''')
    replace('      measured[1] = 0.;\n      return measured;', '''      measured[1] = 0.;
      // Only the simulated sensor supplies truth+noise. The observer itself
      // uses the previous estimate/control prediction and the current measurement.
      if (k > 0 && observer_beta < 1.)
        measured[0] = prior_vx + observer_beta * (measured[0] - prior_vx);
      return measured;''')
    replace('    state = measure(truth, 0);','    state = measure(truth, 0, 0.);')
    replace('      auto next = measure(truth_next, k+1);', '''      double prior_vx = state[0];
      if (success && !invalid && observer_beta < 1.) {
        try { prior_vx = solver.predict(state, control)[0]; }
        catch (const std::exception &) { invalid = true; }
      }
      auto next = measure(truth_next, k+1, prior_vx);''')
    replace('      Numbers row{{"truth", truth}, {"truth_next", truth_next},', '''      Numbers row{{"truth", truth}, {"truth_next", truth_next},
                  {"raw_vx", {truth[0] + noise[6*k]}},
                  {"raw_next_vx", {truth_next[0] + noise[6*(k+1)]}},
                  {"estimated_vx", {state[0]}},
                  {"estimated_next_vx", {next[0]}},
                  {"predicted_next_vx", {prior_vx}},
                  {"observer_beta", {observer_beta}},
                  {"accel_feasibility_margin", {std::min(config.at("input_upper")[0],
                    std::min(previous[0]+config.at("du_upper")[0],
                    p[6]*p[7]+(scalar(config,"command_cap")-state[0])/ts))-
                    std::max(config.at("input_lower")[0],previous[0]+config.at("du_lower")[0])}},''')
    return src

def install(root):
    orig=root/'src/route_controller_calibration.cpp'; dst=root/f'src/{TARGET}.cpp'; cm=root/'CMakeLists.txt'
    src=generate(orig.read_text()); c=cm.read_text()
    anchor='  target_link_libraries(route_controller_calibration PRIVATE fixed_nmpc online_ac reference_path)'
    block=f'\n  add_executable({TARGET} src/{TARGET}.cpp)\n  target_link_libraries({TARGET} PRIVATE fixed_nmpc online_ac reference_path)'
    if c.count(anchor)!=1: raise ValueError('CMake anchor mismatch')
    if dst.exists() and dst.read_text()!=src: raise ValueError('Refuse overwrite of differing source')
    if f'add_executable({TARGET} ' in c and block not in c: raise ValueError('Conflicting target')
    dst.write_text(src)
    if block not in c: cm.write_text(c.replace(anchor,anchor+block,1))
    print('Installed',dst)

def run(a):
    source=a.source.resolve(); out=a.output.resolve(); binary=a.binary.resolve()
    if binary.name!=TARGET or not binary.is_file(): raise ValueError('Build offline observer target first')
    if out.exists(): raise ValueError('Use new output directory')
    if len(set(a.betas))!=len(a.betas) or any(not 0<b<=1 for b in a.betas): raise ValueError('Bad beta list')
    old=json.loads((source/'manifest.json').read_text());
    if old['adaptive_mode']!='full_adapt': raise ValueError('Expected full-adapt source')
    # Reuse exact saved reference, models, settings and noise tapes, not regenerated noise.
    refs={name:source/name for name in old['refs']}
    for name,ref in refs.items():
        if cal.sha(ref)!=old['refs'][name]: raise ValueError('Reference digest mismatch')
    models={name:source/'models'/f'{name}.model' for name in a.models}
    nominal=cal.read_fields(source/'models/Fixed.model','AC_MODEL_V1')
    for model in models.values():
        if not model.is_file(): raise FileNotFoundError(model)
    scenarios=[]
    for ref in refs.values():
        for noise in a.noise:
            for seed in a.seeds:
                name=f'{ref.stem}_{noise}_{seed}'
                sp=source/'scenarios'/name/'settings.txt'
                if not sp.is_file(): raise FileNotFoundError(sp)
                scenarios.append((name,ref,noise,seed,sp))
    out.mkdir(parents=True);(out/'runs').mkdir();(out/'settings').mkdir()
    manifest=dict(scope='offline model-prediction velocity observer; no hardware or constraints changes',source=str(source),source_manifest_sha256=cal.sha(source/'manifest.json'),binary_sha256=cal.sha(binary),models={k:cal.sha(v) for k,v in models.items()},scenario_settings={n:cal.sha(sp) for n,_,_,_,sp in scenarios},betas=a.betas,noise=a.noise,seeds=a.seeds,reference_sha256=old['refs'])
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    rows=[]; total=len(scenarios)*len(a.betas)*len(models)
    for name,ref,noise,seed,sp in scenarios:
      original=cal.read_fields(sp,'NMPC_ROUTE_V1'); lo=float(original['state_lower'][0]);hi=float(original['state_upper'][0]);
      for beta in a.betas:
        settings=dict(original,observer_beta=[beta]); dest_settings=out/'settings'/f'{name}_b{beta:g}.txt';cal.write_fields(dest_settings,'NMPC_ROUTE_V1',settings)
        for model,mp in models.items():
          dest=out/'runs'/f'{name}_{model}_b{beta:g}';dest.mkdir();trace=dest/'trace.csv';start=time.monotonic()
          row=dict(candidate=model,noise=noise,seed=seed,route=ref.name,beta=beta,**{'pass':0},guard=0,reason='unknown')
          try:
            with (dest/'native.log').open('w') as log:
                proc=subprocess.run([str(binary),str(mp),str(ref),str(dest_settings),str(trace),'fixed' if model=='Fixed' else 'full_adapt'],stdout=log,stderr=subprocess.STDOUT,timeout=180)
            row['exit_code']=proc.returncode
            if not trace.exists() or not Path(str(trace)+'.summary').exists(): raise ValueError('native_error_no_trace')
            ns=cal.read_fields(str(trace)+'.summary','ROUTE_SUMMARY_V1');row.update(cal.metrics(trace,nominal));d=np.genfromtxt(trace,delimiter=',',names=True,ndmin=1)
            true_v=np.r_[d['truth_0'],d['truth_next_0'][-1]];raw_v=np.r_[d['raw_vx'],d['raw_next_vx'][-1]];est_v=np.r_[d['estimated_vx'],d['estimated_next_vx'][-1]]
            margins=d['accel_feasibility_margin'];fail=np.flatnonzero(d['solver_success']!=1)
            row.update(true_v_min=float(true_v.min()),true_v_max=float(true_v.max()),raw_v_max=float(raw_v.max()),estimated_v_max=float(est_v.max()),raw_v_rmse=cal.rms(raw_v-true_v),estimated_v_rmse=cal.rms(est_v-true_v),min_accel_margin=float(margins.min()),first_failure_step=int(fail[0]+1) if len(fail) else 0,actor_updates=int(ns['actor_updates'][0]),critic_updates=int(ns['critic_updates'][0]),reached_end=int(ns['reached_end'][0]))
            row['pass']=int(proc.returncode==0 and row['reached_end']==1 and row['failed_solves']==0 and row['finite_metrics'])
            row['speed_guard']=int(np.isfinite(true_v).all() and np.isfinite(est_v).all() and true_v.min()>=lo-1e-6 and true_v.max()<=hi+1e-6 and est_v.min()>=lo-1e-6 and est_v.max()<=hi+1e-6)
            row['guard']=int(row['pass'] and row['speed_guard'] and max(row['max_cte_mm'],row['measured_cte_peak_mm'])<=50 and max(row['heading_peak_deg'],row['measured_heading_peak_deg'])<=math.degrees(.15))
            row['reason']='completed' if row['pass'] else 'incomplete_or_solver_failure'
            # For beta=1, ensure numerical equivalence with the corresponding old run.
            if beta==1:
                oldtrace=source/'runs'/f'{name}_{model}'/'trace.csv'
                if oldtrace.exists():
                    previous=np.genfromtxt(oldtrace,delimiter=',',names=True,ndmin=1)
                    cols=['truth_0','state_0','a','steering','true_cte_m','solver_success']
                    row['raw_parity']=int(len(previous)==len(d) and all(np.allclose(previous[k],d[k],rtol=1e-9,atol=1e-10,equal_nan=True) for k in cols))
          except (ValueError,KeyError,OSError,IndexError,subprocess.TimeoutExpired) as e:row['reason']=str(e)
          row['elapsed_s']=round(time.monotonic()-start,3);rows.append(row);cal.write_csv(out/'runs.csv',rows)
          print(f'[{len(rows)}/{total}] {name} {model} beta={beta:g}: pass={row["pass"]}, guard={row["guard"]}, RMSE={row.get("rmse_cte_mm","NA")}, margin={row.get("min_accel_margin","NA")}',flush=True)
    summary=[]
    for noise in a.noise:
      for beta in a.betas:
        for model in models:
          rr=[r for r in rows if r['noise']==noise and r['beta']==beta and r['candidate']==model];ok=[r for r in rr if r['pass']]
          def mean(k):return float(np.mean([r[k] for r in ok])) if ok else None
          summary.append(dict(noise=noise,beta=beta,candidate=model,runs=len(rr),passed=len(ok),guard_passed=sum(r['guard'] for r in rr),raw_parity=sum(r.get('raw_parity',0) for r in rr) if beta==1 else '',mean_rmse_cte_mm=mean('rmse_cte_mm'),mean_heading_rmse_deg=mean('heading_rmse_deg'),mean_raw_v_rmse=mean('raw_v_rmse'),mean_estimated_v_rmse=mean('estimated_v_rmse'),worst_true_v_max=max((r.get('true_v_max',-math.inf) for r in rr),default=None),worst_margin=min((r.get('min_accel_margin',math.inf) for r in rr),default=None),mean_qr_step_rel=mean('qr_mean_step_rel'),mean_p_step_rel=mean('p_mean_step_rel')))
    cal.write_csv(out/'observer_summary.csv',summary)
    print('Saved:',out/'observer_summary.csv')
    return 0

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    i=sub.add_parser('install');i.add_argument('--root',type=Path,default=ROOT)
    r=sub.add_parser('run');r.add_argument('--source',type=Path,required=True);r.add_argument('--output',type=Path,required=True);r.add_argument('--binary',type=Path,default=ROOT/'build'/TARGET);r.add_argument('--betas',type=float,nargs='+',default=[1,.5,.35,.2]);r.add_argument('--models',nargs='+',default=['Fixed','V20','H09','H07']);r.add_argument('--noise',nargs='+',default=['high','stress']);r.add_argument('--seeds',type=int,nargs='+',default=[101,102,103,104,105]);a=p.parse_args()
    if a.cmd=='install':install(a.root.resolve());return 0
    return run(a)
if __name__=='__main__':raise SystemExit(main())
