"""Offline-only paired camera/Pi identification. No source modification, no actuator output."""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

L=.25
LAG=.16 # effective alignment assumption, not measured servo delay
MODES=('fixed','actor','critic','full')
KNOTS=np.array([.4238548,.3532647,.2682347,.1731373,.0868668,.0217429,-.0346928,
                 -.1089632,-.1921328,-.2741823,-.3394150,-.3822139,-.4179573])
def base(servo,mapping):
    servo=np.asarray(servo)
    if mapping=='V1155A':
        return np.where(servo==72,0.,np.interp(servo,np.arange(45,106,5),KNOTS))
    if mapping!='legacy':raise ValueError('Unknown mapping')
    p=servo-75.
    return np.tan(np.deg2rad(-np.clip(.9666368131*p-.0002282854502*p**3,-22.835397,22.835397)))
def summary(p):
    return dict(l.split('=',1) for l in p.read_text().splitlines() if '=' in l)
def wrap(x):return np.angle(np.exp(1j*x))
def paired(folder,tag,key):
    h=pd.read_csv(folder/'hse2.csv');c=pd.read_csv(folder/'tracking_control.csv')
    a=pd.read_csv(tag);meta=summary(folder/'summary.txt');u=h.host_s.to_numpy();t=a.time_s.to_numpy()
    if not np.all(np.diff(u)>0) or not np.all(np.diff(t)>0):raise ValueError('invalid timestamps')
    valid=(a.tracking_valid.to_numpy()==1)&np.isfinite(a[['x_m','y_m','yaw_rad','v_mps']]).all(axis=1).to_numpy()
    # Never unwrap through invalid/missing rows. Original tag yaw may wrap;
    # only valid triples are used for alignment.
    yaw=a.yaw_rad.to_numpy()
    cam_start=t[valid&(a.v_mps.to_numpy()>.05)][0]
    pi_start=u[h.speed.to_numpy()>.05][0]
    anchor=cam_start-pi_start; start,end=c.host_s.iloc[[0,-1]]
    pair=valid[:-2]&valid[1:-1]&valid[2:]&(t[2:]-t[:-2]<.32)
    def loss(off):
        q=t-off; k=pair&(q[:-2]>=pi_start-.3)&(q[2:]<=end+.2)
        if k.sum()<20:return np.inf
        e=wrap(yaw-np.interp(q,u,h.yaw.to_numpy()))
        return np.mean(np.hypot(wrap(e[2:]-e[:-2])[k],.002))
    off=min(anchor+np.arange(-.8,.801,.005),key=loss)
    if not np.isfinite(loss(off)):raise ValueError('alignment failure')
    i=np.flatnonzero(valid);tv=t[i];yv=np.unwrap(yaw[i]);q=tv-off
    # Camera velocity at rear axle, assuming 100 mm tag-to-rear.
    z=a.x_m.to_numpy()[i]+1j*a.y_m.to_numpy()[i]-.10*np.exp(1j*yv)
    r=np.full(len(i),np.nan);v=r.copy()
    for block in np.split(np.arange(len(i)),np.flatnonzero(np.diff(tv)>.26)+1):
        for j in block:
            jj=block[abs(tv[block]-tv[j])<=.60]
            if len(jj)<5 or np.ptp(tv[jj])<.45:continue
            tau=tv[jj]-tv[jj].mean();norm=np.dot(tau,tau)
            r[j]=np.dot(tau,yv[jj]-yv[jj].mean())/norm
            v[j]=(np.dot(tau,z[jj]-z[jj].mean())/norm*np.exp(-1j*yv[j])).real
    k=(q>start+.6)&(q<end-.2)&np.isfinite(r)&(v>.14)&(v<.26)
    q,v,r=q[k],v[k],r[k]
    si=np.searchsorted(u,q-LAG,side='right')-1
    if not len(q) or min(si)<0:raise ValueError('insufficient paired samples')
    servo=h.servo.to_numpy()[si]
    # Fit quasi-static portions only. Include transition data in separate
    # dynamic validation; no extrapolation across tag loss.
    steady=[]
    for time in q:
        cmd=h.servo.to_numpy()[(u>=time-.5)&(u<=time+.04)]
        steady.append(len(cmd)>=8 and np.ptp(cmd)<=4)
    return pd.DataFrame(dict(key=key,mapping=meta['servo_mapping'],t=q,lag=LAG,
        servo=servo,nominal=base(servo,meta['servo_mapping']),target=L*r/v,
        steady=steady,weight_speed=v,offset=off))
def design(df):
    x=df.nominal.to_numpy()
    return np.c_[np.ones(len(x)),np.maximum(x,0),np.minimum(x,0)]
def fit(df):
    # The 02-Jan campaign has too few steady right-turn samples (especially A).
    # Fit an effective dynamic response; never call it a static calibration.
    if sum(df.nominal>.06)<30 or sum(df.nominal<-.06)<30:raise ValueError('insufficient two-sided support')
    # Balance runs, avoid overweighting longer trajectories.
    count=df.groupby('key').key.transform('size').to_numpy()
    weight=np.sqrt(len(df)/(count*df.key.nunique()))
    X=design(df);y=df.target.to_numpy()
    return least_squares(lambda p:weight*(X@p-y),[0,1,1],
        bounds=([-.10,.40,.40],[.10,1.40,1.40]),loss='soft_l1',f_scale=.03).x
def error(df,p):
    # Effective yaw-rate residual, in deg/s, using measured rear speed.
    if len(df)==0:return dict(n=0,baseline_dps=None,candidate_dps=None)
    v=df.weight_speed.to_numpy(); y=df.target.to_numpy()
    e0=np.degrees(v/L*(df.nominal.to_numpy()-y))
    e1=np.degrees(v/L*(design(df)@p-y))
    return dict(n=len(df),baseline_dps=float(np.sqrt(np.mean(e0**2))),candidate_dps=float(np.sqrt(np.mean(e1**2))))
def run(pi,tag,out):
    out.mkdir(parents=True,exist_ok=False)
    files={}
    for s in sorted(pi.rglob('summary.txt')):
        meta=summary(s);split=s.parent.name.split('_')
        if len(split)<5 or split[2] not in list('ABCD'):continue
        key=split[2]+'_'+meta['mode'].split('_')[0]
        files[key]=s.parent  # latest timestamp; A retries kept separate, never paired twice
    expected={a+'_'+b for a in 'ABCD' for b in MODES}
    if files.keys()!=expected:raise ValueError('expected exactly 16 latest route/mode pairs')
    df=pd.concat([paired(folder,tag/(key+'_2.csv'),key) for key,folder in sorted(files.items())],ignore_index=True)
    result={};folds=[]
    for mapping,g in df.groupby('mapping'):
        labels=g.key if mapping=='V1155A' else g.key.str[0]
        for fold in sorted(labels.unique()):
            test=g[labels==fold];train=g[labels!=fold];p=fit(train)
            folds.append(dict(mapping=mapping,held_out=fold,**error(test,p),
                    **{'steady_'+k:v for k,v in error(test[test.steady],p).items()}))
        p=fit(g);servo=g.servo.to_numpy(); steady=g[g.steady]
        nominal=base(np.arange(45,106),mapping)
        pred=p[0]+p[1]*np.maximum(nominal,0)+p[2]*np.minimum(nominal,0)
        # Keep physical commands and limits unchanged: the table is an estimate
        # only. Some extreme knots are not supported by steady observations.
        monotonic=bool(np.all(np.diff(pred)<=1e-12))
        if not monotonic:raise ValueError('nonmonotone candidate')
        result[mapping]=dict(offset=float(p[0]),left_gain=float(p[1]),right_gain=float(p[2]),
          steady_n=len(steady),steady_left_n=int(sum(steady.nominal>.06)),steady_right_n=int(sum(steady.nominal<-.06)),
          steady_servo_min=int(steady.servo.min()),steady_servo_max=int(steady.servo.max()),
          lag_s=LAG,monotone=True,fit_scope='dynamic effective curvature, not static calibration or mechanical angle')
    cfg=dict(version='V1159B_SHADOW_ONLY',control=False,wheelbase_m=L,groups=result,folds=folds,
       inputs=[dict(key=k,pi=files[k].name,tag_sha256=hashlib.sha256((tag/(k+'_2.csv')).read_bytes()).hexdigest()) for k in sorted(files)])
    (out/'steering_candidate.json').write_text(json.dumps(cfg,indent=2)+'\n')
    pd.DataFrame(folds).to_csv(out/'steering_cv.csv',index=False)
    print(json.dumps(cfg,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pi',type=Path,required=True);p.add_argument('--tag',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();run(a.pi,a.tag,a.out)
