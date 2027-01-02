"""V11.5.8: capture with unchanged HSE2, replay HSE3 after the runner exits.
No camera or serial access here. Replay never feeds the vehicle.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT/'hardware_runs'
CAPTURES=ROOT/'hse3_captures'
sys.path.insert(0,str(ROOT/'v1159'))
from steering_shadow import process as steering_shadow
FIELDS='packet_seq enc_ms imu_ms reported_ticks reported_pwm physical_vx raw_x raw_y raw_yaw raw_r reported_servo'.split()
OUT='x_cg y_cg yaw vx r bias rejected servo_valid servo_residual_rps old_x old_y old_yaw travel nis_r nis_heading nis_speed nis_rest nis_bias'.split()
CANDIDATES={
    'original':(.94464,-.02651,-.00282,1.014),
    # Exploratory fit on 26 historical runs, not a validated controller.
    'simple_experimental':(.9577209123923025,-.022145869621707587,0.,1.0127608249108941),
}
MODES=('fixed','actor_adapt','critic_adapt','full_adapt')

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def metadata(folder):
    return dict(s.split('=',1) for s in (folder/'summary.txt').read_text().splitlines() if '=' in s)

def verify_meta(meta):
    required=dict(hse2_hardware='1',hse2_control='1',hse2_valid='1',hse2_clock_screen='1',
                  initial_pose_source='manual',state_estimator='hse2')
    if any(meta.get(k)!=v for k,v in required.items()):
        raise ValueError('not a valid HSE2 hardware log with manual start')
    if meta.get('servo_mapping') not in ['legacy','V1155A']:
        raise ValueError('unknown servo mapping')
    geometry=meta.get('hse2_geometry','off')
    if geometry not in ['off','V1155C'] or meta.get('hse2_geometry_tag_origin','0')!=('0' if geometry=='off' else '1'):
        raise ValueError('unknown geometry/origin configuration')
    return 'off' if geometry=='off' else 'geometry'

def replay_folder(folder, dest):
    meta=metadata(folder)
    base=verify_meta(meta)
    with (folder/'tracking_states.csv').open() as f:
        rows=[row for row in csv.DictReader(f) if row['accepted']=='1']
    with (folder/'hse2.csv').open() as f:
        live=list(csv.DictReader(f))
    if not rows or len(rows)!=len(live) or len(live)!=int(meta['hse2_rows']):
        raise ValueError('incomplete input')
    times=[float(r['host_s']) for r in live]
    if any(not math.isfinite(t) for t in times) or any(b<=a for a,b in zip(times,times[1:])):
        raise ValueError('nonmonotonic host time')
    if any(r['packet_seq']!=l['seq'] for r,l in zip(rows,live)):
        raise ValueError('sequence mismatch')
    if any(abs(float(r['host_s'])-t)>1e-8 for r,t in zip(rows,times)):
        raise ValueError('timestamp mismatch')
    payload=''.join(' '.join(r[k] for k in FIELDS)+'\n' for r in rows)
    output=[]
    info=dict(experiment='V1159AB1_HSE3_POST_STOP_SHADOW',hse3_control=False,source=folder.name,
              source_reason=meta['reason'],route_goal_reached=meta.get('route_goal_reached'),
              stop_ack=meta.get('stop_ack'),stationary_confirmed=meta.get('stationary_confirmed'),
              servo_mapping=meta['servo_mapping'],hse2_geometry=meta.get('hse2_geometry','off'),
              rows=len(rows),hse3_replay_sha256=digest(ROOT/'build/hse3_replay'),
              raw_sha256={n:digest(folder/n) for n in ['summary.txt','tracking_states.csv','hse2.csv']},
              candidates={})
    # Verify exact logged HSE2 baseline independently for each native replay.
    for label,params in CANDIDATES.items():
        proc=subprocess.run([str(ROOT/'build/hse3_replay'),*map(str,params),meta['servo_mapping'],base],
                            input=payload,text=True,stdout=subprocess.PIPE,check=True)
        vals=[dict(zip(OUT,map(float,line.split()),strict=True)) for line in proc.stdout.splitlines()]
        if len(vals)!=len(rows):raise ValueError('native replay row mismatch')
        worst=0.
        for old,row in zip(live,vals):
            if not all(math.isfinite(v) for v in row.values()):raise ValueError('nonfinite output')
            worst=max(worst,*(abs(float(old[k])-row['old_'+k]) for k in ['x','y','yaw']))
        if worst>1e-7:raise ValueError('HSE2 native baseline mismatch: '+str(worst))
        info['candidates'][label]=dict(params=dict(zip(['scale','turn_m','bend_m','heading'],params)),
            replay_match=True,max_baseline_error=worst,reject_rows=sum(v['rejected']!=0 for v in vals))
        output.append((label,vals))
    # All validation complete; never modify source logs.
    dest.mkdir(parents=True,exist_ok=False)
    with (dest/'hse3_shadow.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['seq','host_s','logged_x','logged_y','logged_yaw']+
                   [label+'_'+k for label,_ in output for k in OUT if not k.startswith('old_')])
        for i,old in enumerate(live):
            w.writerow([old['seq'],times[i],old['x'],old['y'],old['yaw']]+
                       [v[i][k] for _,v in output for k in OUT if not k.startswith('old_')])
    (dest/'hse3_shadow.json').write_text(json.dumps(info,indent=2)+'\n')
    print('HSE3 SHADOW REPLAY PASS',folder.name,len(rows),'rows; source status:',meta['reason'])
    return info

def archive(folder,side,rc):
    CAPTURES.mkdir(exist_ok=True)
    archive=CAPTURES/(folder.name+'_V1159AB1_SHADOW.tar.gz')
    if archive.exists():raise FileExistsError(str(archive))
    with tempfile.NamedTemporaryFile(dir=CAPTURES,suffix='.tmp',delete=False) as f:
        tmp=Path(f.name)
    try:
        with tarfile.open(tmp,'w:gz') as tar:
            tar.add(folder,arcname=folder.name)
            tar.add(side,arcname=folder.name+'/hse3_post_stop')
        tmp.rename(archive)
    finally:
        tmp.unlink(missing_ok=True)
    print('HSE3 capture:',archive,'HSE2 exit:',rc)
    return archive

def collect(folder,rc):
    CAPTURES.mkdir(exist_ok=True)
    side=CAPTURES/(folder.name+'_post_stop')
    if side.exists():raise FileExistsError(str(side))
    try:
        replay_folder(folder,side)
        okay=True
    except Exception as e:
        side.mkdir(exist_ok=True)
        (side/'replay_error.txt').write_text(str(e)+'\n')
        print('HSE3 replay incomplete:',e,file=sys.stderr)
        okay=False
    try:
        steering_shadow(folder,side/'steering_v1159b')
    except Exception as e:
        side.mkdir(exist_ok=True)
        (side/'steering_replay_error.txt').write_text(str(e)+'\n')
        print('V1159B steering replay incomplete:',e,file=sys.stderr)
        okay=False
    archive(folder,side,rc)
    return okay

def run_hardware(args):
    # Full build and offline tests before ever invoking original hardware launcher.
    subprocess.run(['bash','hse3/build.sh'],cwd=ROOT,check=True)
    RUNS.mkdir(exist_ok=True)
    before={p.name for p in RUNS.iterdir() if p.is_dir()}
    # Do not pass arbitrary extra flags or CTE x2. Original safety path owns all decisions.
    command=['bash','tools/run_hse2_hardware.sh']
    if args.geometry:command+=['--geometry']
    command += [args.route,args.mode]+args.pose
    rc=subprocess.call(command,cwd=ROOT)
    after=[p for p in RUNS.iterdir() if p.is_dir() and p.name not in before]
    if len(after)!=1:
        print('Expected one new run folder, found',len(after),'raw logs retained; use replay explicitly.',file=sys.stderr)
        return rc or 2
    try: okay=collect(after[0],rc)
    except Exception as e:
        print('Capture error:',e,file=sys.stderr)
        return rc or 2
    return rc or (0 if okay else 2)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='cmd',required=True)
    run=sub.add_parser('run')
    run.add_argument('--geometry',action='store_true')
    run.add_argument('route',choices=list('ABCD'))
    run.add_argument('mode',choices=MODES)
    run.add_argument('pose',nargs='*',metavar='X_Y_YAW')
    old=sub.add_parser('replay')
    old.add_argument('folder',type=Path)
    old.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.cmd=='replay':
        replay_folder(a.folder,a.out)
        return 0
    if a.geometry and a.route!='A':p.error('original geometry admission is A only')
    if len(a.pose) not in (0,3):p.error('provide no pose or X Y yaw')
    if a.pose:
        try: valid=all(math.isfinite(float(i)) for i in a.pose)
        except ValueError: valid=False
        if not valid:p.error('invalid pose')
    return run_hardware(a)
if __name__=='__main__':
    sys.exit(main())
