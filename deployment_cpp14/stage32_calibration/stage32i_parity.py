#!/usr/bin/env python3
"""Stage32I offline clean-route ablation; never opens serial or commands hardware.
Run from deployment_cpp14; place alongside calibrate_stage32.py.
"""
import argparse, csv, json, math, subprocess
from pathlib import Path
import numpy as np
import calibrate_stage32 as cal
ROOT=Path(__file__).resolve().parents[1]
TARGET='route_controller_calibration_parity'
PROFILES={'legacy':0,'full_state':1,'reset_vy':2,'projected':3,'mapped':4}

def generate(src):
    def rep(a,b):
        nonlocal src
        if src.count(a)!=1: raise ValueError('Source anchor mismatch: '+a[:100])
        src=src.replace(a,b,1)
    rep('#include <chrono>', '#include <chrono>\n#include "tracking_warm_start.hpp"\n#include "hardware_control.hpp"')
    rep('    const double observer_beta = scalar(config, "observer_beta");', '''    const int parity_profile = integer(config,"parity_profile",0,4);
    const double observer_beta = scalar(config, "observer_beta");
    ensure(observer_beta == 1., "Clean parity experiment requires beta=1");''')
    rep('      measured[1] = 0.;', '''      // full_state is an oracle diagnostic, not an available physical sensor.
      if (parity_profile != 1) measured[1] = 0.;''')
    # Remove the existing call before inserting the projected-guess variant.
    # Match the C++ arguments, not indentation or adjacent comments.
    import re
    pattern = (r"(?m)^[ \t]*solver\.set_step\(\s*state\s*,\s*previous\s*,"
               r"\s*ref\.states\s*,\s*attempt_guess\s*,\s*proposal\.q\s*,"
               r"\s*proposal\.r\s*,\s*proposal\.p\s*\);[ \t]*\n")
    src, count = re.subn(pattern, "", src)
    if count != 1:
        raise ValueError(f"Expected one original solver.set_step, found {count}")
    rep('        auto result = solver.evaluate_and_solve(accel_cap);', '''        if (parity_profile >= 3)
          project_tracking_guess(solver,config,state,previous,accel_cap,attempt_guess);
        solver.set_step(state, previous, ref.states, attempt_guess, proposal.q,
                        proposal.r, proposal.p);
        auto result = solver.evaluate_and_solve(accel_cap);''')
    rep('      if (success) {\n        fail_streak = 0;', '''      const bool solver_ok = success;
      const auto requested = control;
      bool mapping_ok = true;
      double mapped_speed = state[0]+(control[0]-p[6]*p[7])*ts;
      double mapped_servo = -1.;
      if (success && parity_profile == 4) {
        try {
          HardwareLimits limits;
          limits.max_speed = scalar(config,"max_speed");
          limits.max_steering = scalar(config,"max_steering");
          limits.servo_sign = static_cast<int>(scalar(config,"servo_sign"));
          auto cmd = hardware_command(state[0], control[0], control[1], ts,
                p[6]*p[7], limits,
                std::max(config.at("input_lower")[1],previous[1]+config.at("du_lower")[1]),
                std::min(config.at("input_upper")[1],previous[1]+config.at("du_upper")[1]));
          mapped_speed=cmd.speed; mapped_servo=cmd.servo;
          std::vector<double> applied{(cmd.speed-state[0])/ts+p[6]*p[7],cmd.steering};
          mapping_ok = !cmd.clipped && cmd.speed <= scalar(config,"command_cap")+1e-9
                        && cmd.speed >= config.at("state_lower")[0]-1e-5;
          for(int j=0;j<2;++j) {
            const double du=applied[j]-previous[j];
            mapping_ok = mapping_ok && applied[j]>=config.at("input_lower")[j]-1e-5
              && applied[j]<=config.at("input_upper")[j]+1e-5
              && du>=config.at("du_lower")[j]-1e-5
              && du<=config.at("du_upper")[j]+1e-5;
          }
          if(mapping_ok) control=applied;
        } catch(const std::exception &) { mapping_ok=false; }
        if(!mapping_ok) { success=false; control=previous; }
      }
      if (success) {
        fail_streak = 0;''')
    rep('if (success) truth_next = plant.predict(truth, control);', '''if (success) {
          truth_next = plant.predict(truth, control);
          // reset_vy is a model-structure diagnostic only. The RK4 lateral
          // dynamics still run within each step; do not interpret as a real plant.
          if(parity_profile == 2) truth_next[1] = 0.;
        }''')
    rep('      Numbers row{{"truth", truth}, {"truth_next", truth_next},', '''      Numbers row{{"truth", truth}, {"truth_next", truth_next},
                  {"parity_profile", {static_cast<double>(parity_profile)}},
                  {"solver_ok_before_mapping", {solver_ok ? 1. : 0.}},
                  {"mapping_ok", {mapping_ok ? 1. : 0.}},
                  {"requested_control", requested},
                  {"mapped_speed", {mapped_speed}},
                  {"mapped_servo", {mapped_servo}},''')
    return src

def install(root):
    src=generate((root/'src/route_controller_calibration_mismatch.cpp').read_text())
    dst=root/'src'/f'{TARGET}.cpp'; cm=root/'CMakeLists.txt'; c=cm.read_text()
    anchor='  target_link_libraries(route_controller_calibration_mismatch PRIVATE fixed_nmpc online_ac reference_path)'
    block=f'\n  add_executable({TARGET} src/{TARGET}.cpp)\n  target_link_libraries({TARGET} PRIVATE fixed_nmpc online_ac reference_path hardware_control)'
    if c.count(anchor)!=1: raise ValueError('CMake anchor mismatch')
    if dst.exists() and dst.read_text()!=src: raise ValueError('Refuse overwrite of differing source')
    if f'add_executable({TARGET} ' in c and block not in c: raise ValueError('Conflicting target')
    dst.write_text(src)
    if block not in c: cm.write_text(c.replace(anchor,anchor+block,1))
    print('Installed',dst)

def run(a):
    src=a.source.resolve(); out=a.output.resolve(); binary=a.binary.resolve()
    if out.exists(): raise ValueError('Use new output directory')
    if binary.name!=TARGET or not binary.is_file(): raise ValueError('Build parity target first')
    inp=src/'inputs/nominal'; ref=inp/'reference_open_racing.csv'
    scenario=inp/'scenarios/reference_open_racing_clean_201/settings.txt'
    config=cal.read_fields(scenario,'NMPC_ROUTE_V1')
    if np.any(config['measurement_noise']!=0) or not np.array_equal(config['plant_model'],config['model']): raise ValueError('Expected clean nominal settings')
    if float(config['seed'][0])!=201: raise ValueError('Expected seed 201')
    models={n:inp/'models'/f'{n}.model' for n in a.models}
    nom=cal.read_fields(inp/'models/Fixed.model','AC_MODEL_V1')
    out.mkdir(parents=True); rows=[]
    (out/'manifest.json').write_text(json.dumps(dict(scope='clean offline structural ablation; not a hardware-equivalent plant',source=str(src),settings_sha256=cal.sha(scenario),reference_sha256=cal.sha(ref),binary_sha256=cal.sha(binary),models={n:cal.sha(p) for n,p in models.items()},profiles=PROFILES),indent=2))
    for profile,idx in PROFILES.items():
      for name,model in models.items():
        dest=out/f'{profile}_{name}';dest.mkdir();sp=dest/'settings.txt';trace=dest/'trace.csv'
        cal.write_fields(sp,'NMPC_ROUTE_V1',dict(config,observer_beta=[1.],parity_profile=[idx]))
        row=dict(profile=profile,candidate=name,**{'pass':0},guard=0,budget60=0,legacy_parity='',reason='unknown')
        try:
          with (dest/'native.log').open('w') as log:
            rc=subprocess.run([str(binary),str(model),str(ref),str(sp),str(trace),'fixed' if name=='Fixed' else 'full_adapt'],stdout=log,stderr=subprocess.STDOUT,timeout=180).returncode
          row['exit_code']=rc
          ns=cal.read_fields(str(trace)+'.summary','ROUTE_SUMMARY_V1');row.update(cal.metrics(trace,nom))
          d=np.genfromtxt(trace,delimiter=',',names=True,ndmin=1)
          speed=np.r_[d['truth_0'],d['truth_next_0'][-1]]; est=np.r_[d['state_0'],d['estimated_next_vx'][-1]]
          lo=config['state_lower'][0]; hi=config['state_upper'][0]
          row.update(reached_end=int(ns['reached_end'][0]),true_vy_rms=cal.rms(d['truth_1']),true_vy_peak=float(np.max(np.abs(d['truth_1']))),true_v_min=float(speed.min()),true_v_max=float(speed.max()),min_margin=float(d['accel_feasibility_margin'].min()),mapping_failures=int(np.sum(d['mapping_ok']!=1)),solver_failures=int(np.sum(d['solver_ok_before_mapping']!=1)),actor_updates=int(ns['actor_updates'][0]),critic_updates=int(ns['critic_updates'][0]),retry_steps=int(np.sum(d['solver_attempts']>1)))
          row['pass']=int(rc==0 and row['reached_end'] and row['failed_solves']==0 and row['finite_metrics'])
          row['guard']=int(row['pass'] and max(row['max_cte_mm'],row['measured_cte_peak_mm'])<=50 and max(row['heading_peak_deg'],row['measured_heading_peak_deg'])<=math.degrees(.15) and min(speed.min(),est.min())>=lo-1e-6 and max(speed.max(),est.max())<=hi+1e-6)
          row['budget60']=int(row['pass'] and row['solve_max_ms']<60)
          row['reason']='completed' if row['pass'] else 'mapping_failure' if row['mapping_failures'] else 'incomplete_or_solver_failure'
          if profile=='legacy':
            old=src/'nominal/runs'/f'reference_open_racing_clean_201_{name}_b1/trace.csv'
            prev=np.genfromtxt(old,delimiter=',',names=True,ndmin=1)
            cols=['truth_0','truth_1','truth_2','truth_4','truth_5','state_0','a','steering','true_cte_m','solver_success']
            row['legacy_parity']=int(len(prev)==len(d) and all(np.allclose(prev[k],d[k],rtol=1e-9,atol=1e-10,equal_nan=True) for k in cols))
        except (ValueError,OSError,KeyError,IndexError,subprocess.TimeoutExpired) as e:
          row['reason']=str(e)
        rows.append(row);cal.write_csv(out/'parity_summary.csv',rows)
        print(profile,name,'pass=',row['pass'],'guard=',row['guard'],'budget60=',row['budget60'],'CTE=',row.get('rmse_cte_mm'),'vy_rms=',row.get('true_vy_rms'),'parity=',row['legacy_parity'],'reason=',row['reason'],flush=True)
        if profile=='legacy' and row['legacy_parity']!=1: raise RuntimeError('Legacy parity failed; do not interpret ablation')
    return 0

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    i=sub.add_parser('install');i.add_argument('--root',type=Path,default=ROOT)
    r=sub.add_parser('run');r.add_argument('--source',type=Path,required=True);r.add_argument('--output',type=Path,required=True);r.add_argument('--binary',type=Path,default=ROOT/'build'/TARGET);r.add_argument('--models',nargs='+',choices=['Fixed','V20','H09','H07'],default=['Fixed','V20'])
    a=p.parse_args()
    if a.cmd=='install':install(a.root.resolve());return 0
    return run(a)
if __name__=='__main__':raise SystemExit(main())
