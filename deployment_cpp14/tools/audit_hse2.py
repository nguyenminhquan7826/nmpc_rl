"""Offline only. Match C++ results against the independent tracking_states stream."""
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def replay(rows, invalid=False, geometry=False, tag=False):
    payload = ''.join(' '.join(map(str, row))+'\n' for row in rows)
    args = [ROOT/'build/hse2_replay']
    if geometry:
        args += ['--geometry'] + (['--tag-origin'] if tag else [])
    result = subprocess.run(args, input=payload, text=True,
                            capture_output=True)
    if invalid:
        require(result.returncode == 2, 'bad input accepted')
        return
    require(result.returncode == 0, result.stderr)
    out = [list(map(float, line.split())) for line in result.stdout.splitlines()]
    require(len(out) == len(rows), 'replay length')
    return out


def unit():
    rows = [[i,1000+40*i,994+40*i,80*max(0,i-15),int(i>15),
             .167 if i>15 else 0,1,2,3+.004*max(0,i-15),.101 if i>15 else .001]
            for i in range(61)]
    # Independent Python HSE2 width=3 reference, radians and metres.
    target = [.7168543454379737,1.9938885531662274,3.1803499540014273,.0009497010749268065]
    out = replay(rows)
    require(all(abs(a-b)<1e-10 for a,b in zip(out[-1],target)), 'golden turn')
    require(sum(r[5] for r in out)==6 and not any(r[4] for r in out), 'rest/gates')
    for col,value in [(0,3),(1,1000),(2,1042),(2,990)]:
        bad = rows[1].copy()
        bad[col] = value
        replay([rows[0],bad], invalid=True)
    spike = rows[1].copy()
    spike[-1] = 10
    require(replay([rows[0],spike])[-1][4]==1, 'gyro rejection')
    # Invalid first timestamp, counter rollover and a stop after unpowered motion.
    replay([[0,100,102,0,0,0,1,2,0,0]],invalid=True)
    require(len(replay([[0,100,101,0,0,0,1,2,0,0]]))==1, "observed forward skew")
    rollover=replay([[4294967295,4294967280,4294967278,2147483647,0,0,0,0,0,0],
                     [0,24,22,-2147483648,0,0,0,0,0,0]])
    require(rollover[-1][6]>0,'counter rollover')
    coast=[[i,1000+40*i,998+40*i,int(i>0),0,0,0,0,0,0] for i in range(25)]
    require(not any(r[5] for r in replay(coast)),'false bias calibration after motion')
    # Compare live native position calibration with independently calculated
    # V1155C projection. All other output channels must be bit-identical.
    for tag in (False, True):
        projected=replay(rows, geometry=True, tag=tag)
        origin=out[0][2]
        u0=complex(math.cos(origin),math.sin(origin))
        rear0=complex(*out[0][:2])-.11*u0
        for ref,actual in zip(out,projected):
            h=ref[2]
            u=complex(math.cos(h),math.sin(h))
            pos=complex(*ref[:2])
            rear=pos-.11*u
            expected=pos+(.97357684-1)*(rear-rear0)-.02229945j*(u0-u)
            if tag:
                expected+=.01*u0
            require(abs(complex(*actual[:2])-expected)<1e-12,'geometry projection mismatch')
            require(actual[2:]==ref[2:],'geometry changed non-position channels')
    print('PASS V1155C native projection, tag origin and unchanged velocity/yaw')
    print('PASS HSE2 turn, stationary bias, timing, sequence and gyro rejection')


def audit(path, hardware=False):
    def read(name):
        with (path/name).open() as f:
            return list(csv.DictReader(f))
    meta = dict(line.split('=',1) for line in (path/'summary.txt').read_text().splitlines() if '=' in line)
    old = [r for r in read('tracking_states.csv') if r['accepted']=='1']
    live = read('hse2.csv')
    require(len(old)==len(live)==int(meta['hse2_rows']) and len(old)>1, 'sample count')
    keys = 'packet_seq enc_ms imu_ms reported_ticks reported_pwm physical_vx raw_x raw_y raw_yaw raw_r'.split()
    geometry=meta.get('hse2_geometry','off')=='V1155C'
    tag=meta.get('hse2_geometry_tag_origin','0')=='1'
    require(not tag or geometry,'invalid geometry metadata')
    if geometry:
        require(meta['mode'] in ('fixed','actor_adapt','critic_adapt','full_adapt') and
                meta['ground_figure_eight']=='1' and float(meta['tracking_corridor_limit_m'])==.05 and
                float(meta['hse2_geometry_scale'])==.97357684 and
                float(meta['hse2_geometry_turn_m'])==-.02229945 and
                tag==hardware,'invalid geometry configuration')
    out = replay([[r[k] for k in keys] for r in old],geometry=geometry,tag=tag)
    errors, times, stamps = [], [], [0]
    if 'hse2_imu_newer_rows' in meta:
        count = sum((int(r['imu_ms'])-int(r['enc_ms']))%2**32==1 for r in live)
        require(count==int(meta['hse2_imu_newer_rows']), 'asynchronous timestamp count mismatch')
    for i,(a,b,c) in enumerate(zip(old,live,out)):
        require(a['packet_seq']==b['seq'] and a['enc_ms']==b['enc_ms'] and a['imu_ms']==b['imu_ms'], 'packet mismatch')
        for k,v in zip('x y yaw bias reject rest v_filter r vy'.split(),c):
            err = abs(float(b[k])-v)
            require(err<1e-8, f"replay mismatch {b['seq']} {k}")
            errors.append(err)
        times.append(float(a['host_s']))
        if i:
            stamps.append(stamps[-1]+((int(b['enc_ms'])-int(live[i-1]['enc_ms']))%2**32))
    require(all(y>=x for x,y in zip(times,times[1:])) and times[-1]>times[0], 'host time')
    mean = sum(times)/len(times)
    sum_stamps = sum(stamps)/len(stamps)
    ppm = 1e6*(.001*sum((t-mean)*(s-sum_stamps) for t,s in zip(times,stamps))/
               sum((t-mean)**2 for t in times)-1)
    result = {k:v for k,v in meta.items() if k.startswith(('hse2_', 'goal_')) or k in
              'reason route_goal_reached tracking_missed_slots stop_ack stationary_confirmed active_invalid_tel ground_rehearsal'.split()}
    diag=read('hse2_diagnostics.csv')
    require(len(diag)==len(live), 'diagnostic sample count')
    for a,b in zip(live,diag):
        require(a['seq']==b['seq'], 'diagnostic sequence mismatch')
        require(all(math.isfinite(float(v)) for v in b.values()), 'nonfinite covariance/innovation')
        # Cholesky of the symmetric upper-triangle covariance.
        L=[[0.0]*6 for _ in range(6)]
        for i in range(6):
            for j in range(i+1):
                v=float(b[f'P{j}{i}'])-sum(L[i][k]*L[j][k] for k in range(j))
                if i==j:
                    require(v>0, 'non-positive covariance')
                    L[i][j]=math.sqrt(v)
                else:
                    L[i][j]=v/L[j][j]
        for k in ('r','yaw','v','zero','bias'):
            S=float(b[f'variance_{k}'])
            nis=float(a[f'nis_{k}'])
            require((S==-1 and nis==-1) or
                    (S>0 and math.isclose(nis,float(b[f'innovation_{k}'])**2/S,
                                           rel_tol=1e-10,abs_tol=1e-12)), 'NIS mismatch')
    control=read('tracking_control.csv')
    index={r['seq']:r for r in live}
    for c in control:
        r=index[c['packet_seq']]
        for j,k in enumerate('v_filter vy yaw r x y'.split()):
            require(abs(float(c[f'state{j}'])-float(r[k]))<1e-8, f'mixed state {k}')
    result.update(covariance_positive_definite=True,nis_consistent=True,states_checked=len(control),replay_match=True,max_error=max(errors),reject_rows=sum(r[4]!=0 for r in out),
                  mcu_vs_host_ppm=round(ppm,2),duration_s=times[-1]-times[0],
                  max_compute_us=max(float(r['compute_us']) for r in live))
    report = json.dumps(result,indent=2,allow_nan=False)
    print(report)
    (path/'hse2_audit.json').write_text(report+'\n')
    require(meta['hse2_valid']=='1' and meta['state_estimator']=='hse2' and
            meta['hse2_control']=='1', 'invalid HSE2')
    if hardware:
        require(meta['hse2_mode']=='hardware' and meta['ground_rehearsal']=='0' and
                meta['ground_test']=='1' and meta['hse2_clock_screen']=='1',
                'invalid HSE2 physical capture')
    else:
        require(meta['hse2_mode']=='control' and meta['ground_rehearsal']=='1', 'invalid HSE2 PTY')
    require(not any((path/f).exists() for f in ('shadow112.csv','shadow113.csv','ekf_diagnostics.csv')), 'legacy outputs detected')
    # V11.5.4 logs exact terminal snapshot. Old V11.5.3 archives remain readable.
    if 'goal_checked' in meta:
        verified = (meta['goal_checked']=='1' and meta['goal_controller_reached']=='1'
                    and meta['goal_requires_hse']=='1' and all(meta[f'goal_{source}_{metric}_ok']=='1'
                        for source in ('guard','hse') for metric in ('progress','cte','distance')))
        require((meta['route_goal_reached']=='1') == verified, 'terminal evidence mismatch')
    require(control and meta['reason']=='completed' and all(meta[k]=='1' for k in
            ['route_goal_reached','stop_ack','stationary_confirmed']) and
            meta['tracking_missed_slots']=='0' and meta['active_invalid_tel']=='0','incomplete or faulty run')
    if geometry:
        mode=meta['mode']
        actor=int(meta['actor_updates'])
        critic=int(meta['critic_updates'])
        steps=int(meta['tracking_transitions'])
        require(steps>0 and (actor>0 if mode in ('actor_adapt','full_adapt') else actor==0)
                and critic==(steps if mode in ('critic_adapt','full_adapt') else 0),
                'geometry controller learning evidence mismatch')


if __name__=='__main__':
    unit()
    hardware='--hardware' in sys.argv[1:]
    for folder in sys.argv[1:]:
        if folder!='--hardware':audit(Path(folder),hardware=hardware)
