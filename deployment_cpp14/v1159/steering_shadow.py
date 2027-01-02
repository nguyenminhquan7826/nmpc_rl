"""V1159B post-stop effective steering diagnostic. Standard library only.
Never used by the controller. The candidate is not a wheel-angle calibration.
"""
import argparse
import bisect
import csv
import hashlib
import json
import math
from pathlib import Path

CONFIG=Path(__file__).with_name('steering_candidate.json')
KNOTS=(.4238548,.3532647,.2682347,.1731373,.0868668,.0217429,-.0346928,
       -.1089632,-.1921328,-.2741823,-.3394150,-.3822139,-.4179573)
def nominal(servo,mapping):
    if not 45<=servo<=105:raise ValueError('servo outside calibrated domain')
    if mapping=='legacy':
        p=servo-75
        return math.tan(math.radians(-max(-22.835397,min(22.835397,.9666368131*p-.0002282854502*p**3))))
    if mapping!='V1155A':raise ValueError('unknown mapping')
    if servo==72:return 0.
    j=min(11,int((servo-45)//5));f=(servo-45-5*j)/5
    return KNOTS[j]+f*(KNOTS[j+1]-KNOTS[j])
def candidate(x,g):
    return g['offset']+g['left_gain']*max(x,0)+g['right_gain']*min(x,0)
def config(path=CONFIG):
    obj=json.loads(path.read_text())
    if obj.get('version')!='V1159B_SHADOW_ONLY' or obj.get('control') is not False or obj.get('wheelbase_m')!=.25:
        raise ValueError('expected diagnostic-only V1159B configuration')
    if set(obj.get('groups',{}))!={'legacy','V1155A'}:raise ValueError('unknown mapping groups')
    for mapping,g in obj['groups'].items():
        if not (-.10<=g['offset']<=.10 and .4<=g['left_gain']<=1.4 and .4<=g['right_gain']<=1.4 and 0<=g['lag_s']<=.5):
            raise ValueError('invalid calibration parameters')
        table=[candidate(nominal(i,mapping),g) for i in range(45,106)]
        if not all(math.isfinite(v) for v in table) or any(b>a+1e-12 for a,b in zip(table,table[1:])):
            raise ValueError('nonmonotone calibration')
    return obj
def rms(x):return math.sqrt(sum(v*v for v in x)/len(x)) if x else None
def process(folder,out):
    meta=dict(l.split('=',1) for l in (folder/'summary.txt').read_text().splitlines() if '=' in l)
    if meta.get('state_estimator')!='hse2' or meta.get('hse2_valid')!='1':
        raise ValueError('HSE2 log required')
    mapping=meta.get('servo_mapping');obj=config()
    if mapping not in obj['groups']:raise ValueError('unknown mapping')
    g=obj['groups'][mapping]
    with (folder/'hse2.csv').open() as f:h=list(csv.DictReader(f))
    with (folder/'tracking_control.csv').open() as f:controls=list(csv.DictReader(f))
    if len(h)!=int(meta['hse2_rows']) or not h:raise ValueError('missing telemetry')
    if not controls:raise ValueError('missing control samples')
    t=[float(a['host_s']) for a in h];seq=[int(a['seq']) for a in h]
    if not all(map(math.isfinite,t)) or any(b<=a for a,b in zip(t,t[1:])) or any((b-a)%2**32!=1 for a,b in zip(seq,seq[1:])):
        raise ValueError('invalid timeline')
    # Only samples inside the tracking interval are evaluated. Servo field
    # is a reported command, NOT independent angle feedback.
    start,end=float(controls[0]['host_s']),float(controls[-1]['host_s'])
    out.mkdir(parents=True,exist_ok=False)
    errors={k:[[],[]] for k in ['all','left','right','steady']}
    fields=['seq','host_s','reported_servo','delayed_servo','v120_proxy_mps','gyro_radps','valid','steady',
            'nominal_tan','candidate_tan','nominal_pred_r','candidate_pred_r','nominal_residual_r','candidate_residual_r']
    with (out/'steering_shadow.csv').open('x',newline='') as f:
        w=csv.writer(f);w.writerow(fields)
        for i,a in enumerate(h):
            j=bisect.bisect_right(t,t[i]-g['lag_s'])-1
            v=float(a['v120']);r=float(a['raw_r'])
            valid=(start+.6<=t[i]<=end-.2 and j>=0 and .14<v<.26 and math.isfinite(r)
                   and t[i]-g['lag_s']-t[j]<.08 and int(a['reject'])==0)
            if not valid:
                w.writerow([seq[i],t[i],a['servo'],'',v,r,0,0]+['']*6);continue
            s=int(h[j]['servo']);x=nominal(s,mapping);y=candidate(x,g)
            first=bisect.bisect_left(t,t[i]-.5)
            span=[int(b['servo']) for b in h[first:i+1]]
            steady=len(span)>=8 and max(span)-min(span)<=4
            p0=v*x/.25;p1=v*y/.25;e0=r-p0;e1=r-p1
            for key in ['all']+(['left'] if x>.06 else ['right'] if x<-.06 else [])+(['steady'] if steady else []):
                errors[key][0].append(math.degrees(e0));errors[key][1].append(math.degrees(e1))
            w.writerow([seq[i],t[i],a['servo'],s,v,r,1,int(steady),x,y,p0,p1,e0,e1])
    result=dict(experiment='V1159B_SHADOW_ONLY',control=False,source=folder.name,mapping=mapping,
        source_reason=meta['reason'],stop_ack=meta.get('stop_ack'),stationary_confirmed=meta.get('stationary_confirmed'),
        calibration_sha256=hashlib.sha256(CONFIG.read_bytes()).hexdigest(),rows=len(h),params=g,
        note='v120 encoder speed proxy and raw gyro; not independent AprilTag validation',
        diagnostics={k:dict(samples=len(a),nominal_rmse_dps=rms(a),candidate_rmse_dps=rms(b)) for k,(a,b) in errors.items()})
    (out/'steering_shadow.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();print(json.dumps(process(a.run,a.out),indent=2))
