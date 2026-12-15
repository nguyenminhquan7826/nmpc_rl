#!/usr/bin/env python3
"""Consolidate validated speed020 profile locally. No serial I/O; archive, never destroy logs."""
import argparse
import datetime as dt
import re
import shutil
from pathlib import Path

ROOT = Path.cwd()
BASE = ROOT/'hardware_runs/stage36d_C_open_racing_fixed_x2_20261215_200536'
OLD_TARGETS = ('hardware_runner_stage35', 'hardware_runner_stage35_ground',
               'hardware_runner_stage36', 'hardware_runner_stage36_ground')

def require(ok, message):
    if not ok:
        raise SystemExit(message)

def read(p):
    require(p.is_file(), f'Missing: {p}')
    return p.read_text()

def replace(s, old, new):
    require(s.count(old)==1, f'Expected exactly one source anchor: {old!r}')
    return s.replace(old,new,1)

def summary(p, mode, physical):
    q = dict(line.split('=',1) for line in read(p/'summary.txt').splitlines() if '=' in line)
    required = {'mode':mode,'ground_test':str(int(physical)), 'ground_rehearsal':str(int(not physical)),
        'reason':'completed','route_goal_reached':'1','tracking_missed_slots':'0','stop_ack':'1','stationary_confirmed':'1', 'ground_vref020':'1'}
    for k,v in required.items():
        require(q.get(k)==v, f'{p}: {k} expected {v}, got {q.get(k)}')
    require(abs(float(q['tracking_steering_increment_rad'])-.12)<1e-9, 'Wrong steering increment')
    if mode=='full_adapt':
        require(int(q['actor_updates'])>0 and int(q['critic_updates'])>0,'Missing adaptive updates')
    return q

def same_inputs(p):
    for name in ('initial.model','reference.csv','effective_settings.txt'):
        require((p/name).is_file() and (BASE/name).is_file() and (p/name).read_bytes()==(BASE/name).read_bytes(),f'{p}: baseline mismatch: {name}')

def backup(paths, label):
    stamp=dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    dest=ROOT.parent.parent/'nmpc_stage_archive'/f'{label}_{stamp}'
    for p in paths:
        if p.exists():
            q=dest/p.relative_to(ROOT);q.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(p,q)
    print('BACKUP:',dest)
    return dest

def prepare(pty, apply):
    summary(BASE,'fixed',True); summary(pty,'full_adapt',False); same_inputs(pty)
    runner=ROOT/'src/hardware_runner.cpp'; inc=ROOT/'src/tracking_pty_test.inc'; hdr=ROOT/'include/velocity_shadow.hpp'
    cmake=ROOT/'CMakeLists.txt'; test=ROOT/'tests/test_velocity_estimator.cpp'
    s=read(runner); i=read(inc); h=read(hdr); c=read(cmake)
    require('--confirm-adaptive-ground' in s,'Local adaptive gate not found; do not replace with older GitHub code.')
    old='config["du_lower"][1]=-.06;config["du_upper"][1]=.06;'
    new='''config["input_lower"][0] = -4.0;
      config["input_upper"][0] =  4.0;
      config["du_lower"][0] = -0.4;
      config["du_upper"][0] =  0.4;
      config["du_lower"][1] = -0.12;
      config["du_upper"][1] =  0.12;'''
    # Confirm the exact override from the known successful ground executable's source.
    g=read(ROOT/'src/hardware_runner_stage36_ground.cpp')
    require(
        re.sub(r'\s+', '', new) in re.sub(r'\s+', '', g),
        'Stage36 ground source does not match tested x2 constraints'
    )
    require('#include "velocity_shadow_stage36.hpp"' in g,'Stage36 ground estimator not found')
    require('Stage35C requires explicit Fixed ground profile' in g,'Stage36 ground guard not found')
    require('#include "velocity_shadow.hpp"' in s,'Unexpected original runner estimator include')
    s2=replace(s,old,new)
    # Verify the relaxed estimator exactly matches the version used in replay and ground.
    experimental=read(ROOT/'include/velocity_shadow_stage36.hpp')
    require(experimental==read(ROOT/'offline_validation/stage36_velocity/velocity_shadow.hpp'),'Estimator copies differ')
    changes=[('t.enc_ms-last.enc_ms != 40','(t.enc_ms-last.enc_ms < 30 || t.enc_ms-last.enc_ms > 50)'),
        ('if (dt == 40) e.v40 = ticks(t.total_ticks,old.total_ticks)*distance/.04;', 'if (dt >= 30 && dt <= 50) e.v40 = ticks(t.total_ticks,old.total_ticks)*distance/(dt*.001);'),
        ('if (dt == 80) e.v80 = ticks(t.total_ticks,old.total_ticks)*distance/.08;', 'if (dt >= 70 && dt <= 90) e.v80 = ticks(t.total_ticks,old.total_ticks)*distance/(dt*.001);')]
    expected=h
    for a,b in changes: expected=replace(expected,a,b)
    require(expected==experimental,'Canonical and experimental estimator differ beyond verified changes')
    # Keep legacy timing by default; only speed020 enables jitter handling.
    h2=replace(h,'    std::deque<Telemetry> history_;\npublic:', '    std::deque<Telemetry> history_;\n    bool flexible_timing_;\npublic:\n    explicit VelocityShadow(bool flexible_timing=false) : flexible_timing_(flexible_timing) {}')
    h2=replace(h2,changes[0][0], '(flexible_timing_ ? (t.enc_ms-last.enc_ms < 30 || t.enc_ms-last.enc_ms > 50) : t.enc_ms-last.enc_ms != 40)')
    h2=replace(h2,changes[1][0], 'if (flexible_timing_ ? (dt >= 30 && dt <= 50) : dt == 40) e.v40 = ticks(t.total_ticks,old.total_ticks)*distance/(flexible_timing_ ? dt*.001 : .04);')
    h2=replace(h2,changes[2][0], 'if (flexible_timing_ ? (dt >= 70 && dt <= 90) : dt == 80) e.v80 = ticks(t.total_ticks,old.total_ticks)*distance/(flexible_timing_ ? dt*.001 : .08);')
    # A shared .inc is used by all runner variants. Keep its constructor unchanged,
    # and select the canonical mode at compile time only for the main runner.
    # Old stage headers do not implement the bool constructor.
    i2=replace(i,'velocity_shadow::VelocityShadow estimator;', '''#ifdef NMPC_CANONICAL_SPEED020_ESTIMATOR
  velocity_shadow::VelocityShadow estimator(speed020);
#else
  velocity_shadow::VelocityShadow estimator;
#endif''')
    s2=replace(s2,'#include "velocity_shadow.hpp"','#include "velocity_shadow.hpp"\n#define NMPC_CANONICAL_SPEED020_ESTIMATOR 1')
    t=read(ROOT/'offline_validation/stage36_velocity/test_estimator.cpp')
    t=replace(t,'VelocityShadow e;','VelocityShadow e(true);')
    t=replace(t,'    std::cout << "STAGE36B: 8/8 PASS\\n";', '''    VelocityShadow strict;
    strict.update(sample(1,1000,0));
    strict.update(sample(2,1040,96));
    auto legacy = strict.update(sample(3,1090,216));
    assert(legacy.reset && !std::isfinite(legacy.v80));
    std::cout << "Legacy strict mode: PASS\\n";
    std::cout << "Velocity estimator: PASS\\n";''')
    require(not test.exists(),'Canonical estimator test already exists; inspect before applying')
    anchor='  target_compile_options(hardware_runner PRIVATE -Wall -Wextra -Wpedantic)'
    c2=replace(c,anchor,anchor+'''
  add_executable(test_velocity_estimator tests/test_velocity_estimator.cpp)
  target_link_libraries(test_velocity_estimator PRIVATE telemetry)
  target_compile_options(test_velocity_estimator PRIVATE -UNDEBUG)
  add_test(NAME velocity_estimator_contract COMMAND test_velocity_estimator)''')
    edits={runner:s2, inc:i2, hdr:h2, test:t, cmake:c2}
    print('Validated Fixed ground baseline and Full Adapt PTY inputs.')
    for p in edits: print('UPDATE:',p.relative_to(ROOT))
    if not apply:
        print('DRY RUN ONLY. Use --apply after reviewing.')
        return
    backup(edits,'before_consolidation')
    for p,content in edits.items(): p.write_text(content)
    print('Consolidation written. Build and test before any ground run.')

def cleanup(ground, apply):
    summary(ground,'full_adapt',True); same_inputs(ground)
    runner=read(ROOT/'src/hardware_runner.cpp'); hdr=read(ROOT/'include/velocity_shadow.hpp')
    require('NMPC_CANONICAL_SPEED020_ESTIMATOR' in runner and 'flexible_timing_' in hdr,'Canonical migration not present')
    require((ROOT/'build/hardware_runner').is_file(),'Canonical executable missing')
    cmake=ROOT/'CMakeLists.txt'; c=read(cmake); c2=c
    paths=[]
    for name in OLD_TARGETS:
        # Match exact generated three-command block, not arbitrary CMake targets.
        pattern=(r'(?m)^  add_executable\('+name+r'\s+src/'+name+r'\.cpp\)\s*\n'
                 r'  target_link_libraries\('+name+r'\s+PRIVATE hardware_session\)\s*\n'
                 r'  target_compile_options\('+name+r'\s+PRIVATE -Wall -Wextra -Wpedantic\)\s*\n')
        c2,n=re.subn(pattern,'\n',c2)
        require(n==1,f'Expected one generated CMake block: {name}, got {n}')
        paths.extend([ROOT/'src'/f'{name}.cpp', ROOT/'build'/name])
    paths.append(ROOT/'include/velocity_shadow_stage36.hpp')
    # Retain source and test files if another active program references them.
    excluded=set(paths)
    for folder in ('src','include','tests','tools'):
        for p in (ROOT/folder).rglob('*'):
            if not p.is_file() or p in excluded or p.suffix not in ('.cpp','.hpp','.h','.c','.py','.sh','.inc'):
                continue
            data=p.read_text(errors='replace')
            hits=[x for x in (*OLD_TARGETS,'velocity_shadow_stage36.hpp') if x in data]
            require(not hits,f'Active reference in {p}: {hits}; review before cleanup')
    require(not any(x in c2 for x in OLD_TARGETS),'Additional CMake references remain')
    print('Verified successful Full Adapt ground summary and matching baseline inputs.')
    print('ARCHIVE only these paths; preserve all tests and run logs:')
    for p in paths:
        if p.exists(): print(' ',p.relative_to(ROOT))
    if not apply:
        print('DRY RUN ONLY. Use --apply after verifying the run came from the canonical executable.')
        return
    dest=backup([cmake,*paths],'obsolete_stage_runners')
    cmake.write_text(c2)
    for p in paths:
        if p.is_file():
            require((dest/p.relative_to(ROOT)).read_bytes()==p.read_bytes(),f'Backup mismatch: {p}')
            p.unlink()
    print('Archived obsolete runner copies. Reconfigure CMake; logs and tests retained.')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('phase',choices=['prepare','cleanup'])
    ap.add_argument('--run',type=Path,required=True,help='Stage37A full_adapt PTY directory for prepare, canonical Full Adapt ground run for cleanup')
    ap.add_argument('--apply',action='store_true',help='Write changes; default is dry run')
    args=ap.parse_args()
    require((ROOT/'src/hardware_runner.cpp').is_file(),'Run inside deployment_cpp14')
    (prepare if args.phase=='prepare' else cleanup)(args.run.resolve(),args.apply)
if __name__=='__main__':main()
