"""Offline cross-route HSE3 validation. Camera is evaluation only; no hardware access.
Usage: python hse3/validate_bcd.py --pi unpacked_run_dirs --tag unpacked_camera_csv --out directory
The paired segment anchors are specific to the 2026-12-31 BCD campaign.
"""
import argparse, io, subprocess, sys, tarfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear, least_squares

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'tools'))
from geometry_v1155c import project
from servo import diagnose

# Filename/motion-segment starts inferred from time, duration and pose/yaw, not mode label.
PAIRS=[
('B_fixed_20261231_194915','run_B_hairpin_slalom_20261231_194818.csv',796744.21,-.69),
('B_fixed_20261231_200611','B_actor_31.csv',797762.26,1.91),
('B_actor_adapt_20261231_200839','B_actor_31.csv',797909.46,.12),
('B_critic_adapt_20261231_201322','B_critic_31.csv',798195.48,-.07),
('B_full_adapt_20261231_201657','B_full_31.csv',798410.33,-.47),
('C_fixed_20261231_202301','C_fixed_31.csv',798769.99,-.05),
('C_actor_adapt_20261231_202626','C_actor_31.csv',798981.38,-.11),
('C_critic_adapt_20261231_202917','C_critic_31_1.csv',799145.14,-.25),
('C_critic_adapt_20261231_203100','C_critic_31_1.csv',799249.03,0),
('C_actor_adapt_20261231_203422','C_actor_31_1.csv',799450.94,-.20),
('C_full_adapt_20261231_203655','C_full_31_1.csv',799607.26,-.14),
('D_fixed_20261231_204003','D_fixed_31_1.csv',799792.12,-.30),
('D_actor_adapt_20261231_204314','D_actor_31_1.csv',799982.15,-.13),
('D_critic_adapt_20261231_204602','D_critic_31_1.csv',800150.10,-.06),
('D_full_adapt_20261231_204928','D_full_31_1.csv',800358.01,.08)]
PRIOR=np.array([.94464,-.02651,-.00282,1.014])
STEPS=np.array([.001,.001,.001,.001])
# Conservative search envelope, not a hardware approval.
LOW=np.array([.90,-.055,-.025,1.002])
HIGH=np.array([1.00,.015,.025,1.026])
FIELDS='packet_seq enc_ms imu_ms reported_ticks reported_pwm physical_vx raw_x raw_y raw_yaw raw_r reported_servo'.split()

def rms(z): return float(np.sqrt(np.mean(abs(z)**2)))
def wrap(x): return np.angle(np.exp(1j*x))
def read_run(get):
    h,c,p=[pd.read_csv(get(n+'.csv')) for n in ['hse2','tracking_control','reference']]
    raw=pd.read_csv(get('tracking_states.csv'),dtype=str)
    raw=raw[raw.accepted=='1']
    if not np.array_equal(raw.packet_seq.astype(int),h.seq): raise ValueError('sequence mismatch')
    meta=dict(l.split('=',1) for l in get('summary.txt').read().decode().splitlines() if '=' in l)
    assert np.all(np.diff(h.host_s)>0) and np.all(np.diff(c.host_s)>0)
    assert meta['state_estimator']=='hse2' and meta['hse2_valid']=='1'
    return h,c,p,raw[FIELDS].to_csv(index=False,header=False,sep=' '),meta
def replay(run,params=PRIOR):
    proc=subprocess.run([str(ROOT/'build/hse3_replay'),*map(str,params),('legacy' if run['mapping']=='legacy' else 'V1155A')],input=run['raw'],text=True,stdout=subprocess.PIPE,check=True)
    r=np.loadtxt(io.StringIO(proc.stdout)).T
    assert len(r[0])==len(run['u']) and np.isfinite(r).all()
    return r

def prepare(id,route,h,c,p,raw,meta,a,anchor,span,group,cam):
    u=h.host_s.values; t=a.timestamp_s.values if group=='BCD' else a.time_s.values
    assert np.all(np.diff(t)>0)
    yaw=np.unwrap(a.yaw_rad.values);valid=a.tracking_valid.values==1
    start,end=c.host_s.values[[0,-1]]
    # Independent fine time alignment using yaw increments, never xy.
    # Only pairs without a camera gap and overlapping the active interval.
    pairs=valid[2:]&valid[1:-1]&valid[:-2]&(t[2:]-t[:-2]<.32)
    def loss(dt):
        q=t-dt
        k=pairs&(q[:-2]>=start)&(q[2:]<=end)
        if k.sum()<12:return np.inf
        e=yaw-np.interp(q,u,h.yaw)
        return np.mean(np.hypot((e[2:]-e[:-2])[k],.002))
    grid=anchor+np.arange(-span,span+.001,.005)
    dt=min(grid,key=loss)
    k=valid&(t-dt>=start)&(t-dt<=end)
    q=t[k]-dt
    if len(q)<20 or np.ptp(q)<.80*(end-start):raise ValueError(f'insufficient overlap {id} {len(q)}')
    z=(a.x_m.values-.3+1j*a.y_m.values+.01*np.exp(1j*yaw))[k]
    s=np.interp(q,c.host_s,c.progress)
    tangent=np.interp(s,p.s_m,np.unwrap(p.psi_ref_rad))
    curvature=np.interp(s,p.s_m,p.kappa_1_per_m)
    original=h.x.values+1j*h.y.values
    geometry=meta.get('hse2_geometry','off')!='off'
    base=original if geometry else project(h.to_records(index=False))[2]
    run=dict(id=id,route=route,group=group,mode=meta['mode'],reason=meta['reason'],mapping=meta.get('servo_mapping','legacy'),u=u,h=h,c=c,raw=raw,
             q=q,z=z,yaw=yaw[k],s=s,tangent=tangent,curvature=curvature,original=original,
             geom=base,dt=float(dt),boundary=abs(dt-anchor)>span-.006,cam=cam,coverage=np.ptp(q)/(end-start),
             clock_adjust=float(dt-anchor),geometry=geometry)
    r=replay(run)
    # Independent implementation agreement for geometric HSE2.
    assert np.max(abs(base-r[9]-1j*r[10]))<1e-7, id
    run['r']=r
    run['prior']=np.interp(q,u,r[0]+1j*r[1])
    run['prior_yaw']=np.interp(q,u,r[2])
    # Linearize *actual native replay* around the frozen prior.
    cols=[]; yawcols=[]
    for j,step in enumerate(STEPS):
        v=PRIOR.copy();v[j]+=step;rr=replay(run,v)
        cols.append((np.interp(q,u,rr[0]+1j*rr[1])-run['prior'])/step)
        yawcols.append(wrap(np.interp(q,u,rr[2])-run['prior_yaw'])/step)
    run['J']=np.array(cols).T;run['Jy']=np.array(yawcols).T
    return run

def bcd(pi,tag):
    for id,name,stamp,offset in PAIRS:
        d=next(pi.glob('*'+id))
        h,c,p,raw,m=read_run(lambda n:(d/n).open('rb'))
        assert m.get('hse2_geometry')=='off' and m['servo_mapping']=='legacy'
        a=pd.read_csv(tag/name)
        b=a[(a.tracking_valid==1)&(a.v_mps>.05)]
        segs=[b.iloc[i] for i in np.split(np.arange(len(b)),np.flatnonzero(np.diff(b.time_s)>.5)+1) if len(i)>=30]
        seg=min(segs,key=lambda v:abs(v.timestamp_s.iloc[0]-stamp))
        assert abs(seg.timestamp_s.iloc[0]-stamp)<.03
        a=a[(a.timestamp_s>=seg.timestamp_s.iloc[0])&(a.timestamp_s<=seg.timestamp_s.iloc[-1])]
        anchor=seg.timestamp_s.iloc[0]-c.host_s.iloc[0]-offset
        yield prepare(id,id[0],h,c,p,raw,m,a,anchor,.40,'BCD',name)

def a_runs(data):
    sets=[('upload/A_4modes_20261230.tar.gz','upload/A_{}_30_3.csv'),('upload/V1155A_A_4modes_20261231.tar.gz','cam31/A_{}_31.csv'),('da/V1155Da_A_4modes_20261231.tar.gz','da/A_{}_31(1).csv')]
    for g,(archive,cam) in enumerate(sets):
        with tarfile.open(data/archive) as ar:
            for mode in ['fixed','actor','critic','full']:
                name=next(n for n in ar.getnames() if '_'+mode+'_' in n and n.endswith('.gz'))
                with tarfile.open(fileobj=io.BytesIO(ar.extractfile(name).read())) as f:
                    h,c,p,raw,m=read_run(lambda n:f.extractfile(next(b for b in f.getnames() if b.endswith('/'+n))))
                a=pd.read_csv(data/cam.format(mode))
                anchor=a.time_s[(a.tracking_valid==1)&(a.v_mps>.09)].iloc[0]-c.host_s.iloc[0]
                group=['V1154','V1155A','V1155Da'][g]
                yield prepare(group+'_'+mode,'A',h,c,p,raw,m,a,anchor,1.5,group,cam.format(mode))

def fit(runs,heading,bend=True):
    X=[];Y=[]
    # Equal weight to each route, then each run; 0.25m yaw-to-position cost.
    # Mild ridge to preserve prior in poorly observable directions.
    for r in runs:
        nroute=sum(s['route']==r['route'] for s in runs)
        w=1/np.sqrt(len(r['q'])*nroute)
        e=r['prior']-r['z']
        X.extend([w*r['J'].real,w*r['J'].imag])
        Y.extend([-w*e.real,-w*e.imag])
        if heading:
            X.append(w*.25*r['Jy']);Y.append(-w*.25*wrap(r['prior_yaw']-r['yaw']))
    X=np.vstack(X);Y=np.concatenate(Y)
    X=np.vstack([X,np.diag([.25,.25,.25,1.])]);Y=np.r_[Y,np.zeros(4)]
    lo,hi=LOW-PRIOR,HIGH-PRIOR
    if not heading:lo[3]=-1e-12;hi[3]=1e-12
    if not bend:lo[2]=-PRIOR[2]-1e-12;hi[2]=-PRIOR[2]+1e-12
    return PRIOR+lsq_linear(X,Y,bounds=(lo,hi)).x

def local_features(r,window=1.6):
    """Nonoverlapping local displacements, no use of absolute starting pose.
    Use camera yaw only during OFFLINE calibration; integrate nominal ticks and
    signed/absolute yaw increments in the measured body direction.
    """
    q=r['q']; h=r['h']; u=r['u']
    yaw=np.unwrap(r['yaw']); rear=r['z']-.11*np.exp(1j*yaw)
    tick=np.asarray(h.ticks,dtype=float)
    delta=np.diff(tick)
    delta=(delta+2**31)%2**32-2**31
    counts=np.r_[0.,np.cumsum(delta)]
    # local yaw increment from raw heading (not HSE3 scale), unwrap.
    rawyaw=np.unwrap(h.raw_yaw.values)
    rows=[];i=0
    while i<len(q)-1:
        j=np.searchsorted(q,q[i]+window)
        if j>=len(q):break
        if np.max(np.diff(q[i:j+1]))>.20 or q[j]-q[i]>window+.2:
            i+=1;continue
        tt=np.r_[q[i],u[(u>q[i])&(u<q[j])],q[j]]
        theta=np.interp(tt,q[i:j+1],yaw[i:j+1])
        dr=np.diff(theta);dc=np.diff(np.interp(tt,u,counts))*8.356351650350589e-5
        direction=np.exp(1j*.5*(theta[:-1]+theta[1:]))
        if dc.sum()/(tt[-1]-tt[0])<.10:i=j;continue
        features=np.array([sum(dc*direction),sum(dr*direction),sum(abs(dr)*direction)])
        angle=float(np.interp(q[j],u,rawyaw)-np.interp(q[i],u,rawyaw))
        rows.append((features,rear[j]-rear[i],angle,yaw[j]-yaw[i]))
        i=j
    return rows

def fit_local(runs,full=False):
    # Balance per route and run, calibrate heading independently from the yaw increments.
    A=[];B=[];a=[];b=[];weights=[]
    for r in runs:
        windows=r['windows']
        if len(windows)<3:continue
        nroute=sum(s['route']==r['route'] for s in runs)
        w=1/np.sqrt(nroute*len(windows))
        for F,Z,dy,dz in windows:
            A.append(F);B.append(Z);a.append(dy);b.append(dz);weights.append(w)
    A=np.array(A);B=np.array(B);a=np.array(a);b=np.array(b);w=np.array(weights)
    # Robust local residuals, scale 4mm displacement, 0.5deg yaw increment.
    # Use fixed zero bend in simple model, avoid trading scale and |r|.
    def residual(x):
        d=A[:,:len(x)]@x-B
        return np.r_[w*d.real,w*d.imag]*np.sqrt(len(w))
    n=3 if full else 2
    v=least_squares(residual,PRIOR[:n],bounds=(LOW[:n],HIGH[:n]),loss='soft_l1',f_scale=.004).x
    hh=least_squares(lambda x:(a*x[0]-b)*w*np.sqrt(len(w)),[PRIOR[3]],bounds=([LOW[3]],[HIGH[3]]),loss='soft_l1',f_scale=np.deg2rad(.5)).x[0]
    return np.r_[v,[] if full else [0.],hh]

def metric(r,z,yaw,label,params=None):
    e=100*(z-r['z']);ang=np.degrees(wrap(yaw-r['yaw']))
    loc=e*np.exp(-1j*r['tangent'])
    return dict(id=r['id'],route=r['route'],group=r['group'],mode=r['mode'],status=r['reason'],
                model=label,xy_cm=rms(e),mae_xy_cm=np.mean(abs(e)),p95_cm=np.percentile(abs(e),95),
                end_cm=rms(e[r['s']>=np.quantile(r['s'],.8)]),yaw_deg=rms(ang),yaw_bias_deg=np.mean(ang),
                along_cm=rms(loc.real),cross_cm=rms(loc.imag),n=len(e),scale=params[0] if params is not None else np.nan,
                turn=params[1] if params is not None else np.nan,bend=params[2] if params is not None else np.nan,
                heading=params[3] if params is not None else np.nan)

def runmetric(r,params,label):
    rr=replay(r,params)
    return metric(r,np.interp(r['q'],r['u'],rr[0]+1j*rr[1]),np.interp(r['q'],r['u'],rr[2]),label,params)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pi',type=Path,required=True);p.add_argument('--tag',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--a-data',type=Path)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    runs=list(bcd(args.pi,args.tag))
    if args.a_data:runs+=list(a_runs(args.a_data))
    rows=[];align=[];sensitivity=[];zones=[];nis=[];local=[];steering=[];drift=[];stationary=[];yaw_sources=[]
    for r in runs:
        q,u=r['q'],r['u'];h=r['h'];rr=r['r']
        r['windows']=local_features(r)
        yaw_err=np.degrees(wrap(r['prior_yaw']-r['yaw']))
        xy_err=100*abs(r['prior']-r['z'])
        drift.append(dict(id=r['id'],route=r['route'],first_yaw_deg=np.mean(yaw_err[q<=q[0]+1]),
                          last_yaw_deg=np.mean(yaw_err[q>=q[-1]-1]),first_xy_cm=np.mean(xy_err[q<=q[0]+1]),
                          last_xy_cm=np.mean(xy_err[q>=q[-1]-1]),stationary_bias_dps=np.degrees(rr[5][-1])))
        # Use actual legacy mapping or LUT as recorded, and compare alternate
        # model only as diagnostic on the same measured command stream.
        if r['group']=='BCD':
            quiet=h[h.rest==1]
            if len(quiet):
                stationary.append(dict(id=r['id'],n=len(quiet),gyro_bias_dps=np.degrees(quiet.raw_r.mean()),
                    gyro_sd_dps=np.degrees(quiet.raw_r.std()),distinct_counts=quiet.ticks.nunique(),
                    raw_yaw_sd_deg=np.degrees(quiet.raw_yaw.std())))
                dt=(np.diff(h.imu_ms.values.astype(np.int64))%2**32)*.001
                gyro=h.raw_r.values
                integ=np.r_[0,np.cumsum(((gyro[:-1]+gyro[1:])*.5-quiet.raw_r.mean())*dt)]
                hy=np.unwrap(h.raw_yaw.values)
                for label,ya in [('HSE2_yaw',h.yaw.values),('raw_heading',hy),
                    ('raw_heading_1.014',hy[0]+1.014*(hy-hy[0])),
                    ('gyro_only',hy[0]+integ),('gyro_only_1.014',hy[0]+1.014*integ)]:
                    e=np.degrees(wrap(np.interp(q,u,ya)-r['yaw']))
                    yaw_sources.append(dict(id=r['id'],route=r['route'],model=label,rmse_deg=rms(e),
                        last_deg=np.mean(e[q>=q[-1]-1]),first_deg=np.mean(e[q<=q[0]+1])))
            for mapname in ['legacy','V1155A']:
                r2=r.copy();r2['mapping']=mapname
                v=replay(r2)
                try: lag,zero,best=diagnose(u,v,r['c'].host_s.iloc[0],r['c'].host_s.iloc[-1])
                except ValueError:continue
                locked=diagnose(u,v,r['c'].host_s.iloc[0],r['c'].host_s.iloc[-1],lag=.18)[2]
                steering.append(dict(id=r['id'],route=r['route'],model=mapname,best_lag_s=lag,zero_rms_dps=zero,best_rms_dps=best,locked_lag_s=.18,locked_rms_dps=locked))
        if len(r['windows'])>=3:
            v=fit_local([r],True)
            local.append(dict(id=r['id'],route=r['route'],windows=len(r['windows']),scale=v[0],turn=v[1],bend=v[2],heading=v[3]))
        align.append({k:r[k] for k in ['id','cam','dt','clock_adjust','boundary','coverage','geometry']}|dict(pairs=len(q),max_gap_s=max(np.diff(q)),rejected=int(sum(rr[6]>0))))
        for label,pos,yaw in [('logged',r['original'],h.yaw),('HSE2_geometry',r['geom'],rr[11]),('HSE3_prior',rr[0]+1j*rr[1],rr[2])]:
            xy=np.interp(q,u,pos);ya=np.interp(q,u,yaw)
            rows.append(metric(r,xy,ya,label))
            for shift in [-.08,-.04,.04,.08]:
                b=(q+shift>=r['c'].host_s.iloc[0])&(q+shift<=r['c'].host_s.iloc[-1])
                sensitivity.append(dict(id=r['id'],model=label,shift=shift,xy_cm=100*rms(np.interp(q[b]+shift,u,pos)-r['z'][b])))
            for zone,mask in [('left',r['curvature']>.25),('right',r['curvature']<-.25),('straight',abs(r['curvature'])<=.25)]:
                if mask.sum()<10:continue
                e=100*(xy-r['z'])[mask]*np.exp(-1j*r['tangent'][mask])
                zones.append(dict(id=r['id'],route=r['route'],model=label,zone=zone,n=len(e),xy_cm=rms(e),along_bias_cm=e.real.mean(),cross_bias_cm=e.imag.mean()))
        for j,key in enumerate(['gyro','heading','encoder','zero','bias']):
            v=rr[13+j];v=v[v>=0]
            if len(v):nis.append(dict(id=r['id'],channel=key,n=len(v),mean=v.mean(),p95=np.quantile(v,.95),frac_gt_3_84=np.mean(v>3.84)))
    # A holdout must exclude *all* A from calibration. BCD holdout excludes entire route.
    # Failed runs are retained; very short routes/uncertain timing not used for fit.
    train=[r for r in runs if r['coverage']>=.85 and np.ptp(r['s'])>=2 and not r['boundary']]
    pars=[]
    for route in sorted(set(r['route'] for r in runs)):
        tr=[r for r in train if r['route']!=route]
        if not tr:continue
        for label,params in [('LORO_xy',fit(tr,False)),('LORO_xy_yaw',fit(tr,True)),('LORO_simple',fit(tr,True,False)),('LORO_local2',fit_local(tr,False)),('LORO_local3',fit_local(tr,True))]:
            pars.append(dict(held_out=route,model=label,n_train=len(tr),**dict(zip(['scale','turn','bend','heading'],params))))
            for r in runs:
                if r['route']==route:rows.append(runmetric(r,params,label))
    # Final fit on all admissible runs; shadow-only, not an approved default.
    allfit=fit(train,True,False)
    pars.append(dict(held_out='none_in_sample',model='simple_all',n_train=len(train),**dict(zip(['scale','turn','bend','heading'],allfit))))
    for r in runs:rows.append(runmetric(r,allfit,'simple_all_in_sample'))
    for name,data in [('metrics',rows),('alignment',align),('timing_sensitivity',sensitivity),('zones',zones),('nis',nis),('fold_parameters',pars),('local_parameters',local),('steering',steering),('drift',drift),('stationary',stationary),('yaw_sources',yaw_sources)]:
        pd.DataFrame(data).to_csv(args.out/(name+'.csv'),index=False)
    df=pd.DataFrame(rows)
    print(df.groupby(['route','model'])[['xy_cm','yaw_deg','end_cm']].mean().round(3).to_string())
    print(pd.DataFrame(pars).round(6).to_string(index=False))
if __name__=='__main__':main()
