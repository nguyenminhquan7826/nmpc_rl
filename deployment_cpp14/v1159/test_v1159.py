"""No physical transport. Unit contracts and native case replay."""
import argparse,csv,json,math,subprocess,tempfile
from pathlib import Path
from steering_shadow import config,nominal,candidate,process

def write_case(path,cap):
    n=10;dt=.08;v=.18;drag=.02*9.81
    state=[v,0,0,0,0,0];ref=[];guess=[]
    for i in range(n+1):
        x=[v,0,0,0,i*dt*v,0];ref+=x
        if i:guess+=x
    guess += [drag,0]*n
    data=dict(N=[n],Ts=[dt],sqp_max_iter=[7],model=[2.4006,.044,.4,.35,.130952380952381,.119047619047619,.02,9.81,.01],
       state_lower=[.025,-math.inf,-math.inf,-4,-math.inf,-math.inf],state_upper=[.30,math.inf,math.inf,4,math.inf,math.inf],
       input_lower=[-4,-.39855], input_upper=[4,.39855],du_lower=[-.4,-.12],du_upper=[.4,.12],
       beta_max=[.6],vy_abs_max=[.6],q=[12,3,50,6,100.75,100.75],r=[5,10],qf=[120,30,500,60,130,130],
       state=state,previous=[drag,0],reference=ref,guess=guess,first_accel_upper=[cap],lock_steering=[0],bounded_tracking=[1])
    path.write_text('NMPC_SOLVER_CASE_V1159\n'+''.join(f'{k} {len(v)} '+ ' '.join(map(str,v))+'\n' for k,v in data.items()))

def test_solver(probe,root):
    good=root/'good.txt';bad=root/'bad.txt';write_case(good,.4);write_case(bad,-2.)
    for case,expect in [(good,1),(bad,0)]:
        for legacy in ([],['--legacy']):
            r=subprocess.run([str(probe),'--case',str(case),*legacy],capture_output=True,text=True,check=True,timeout=15)
            first=r.stdout.split(' status=',1)[0]
            fields=dict(i.split('=',1) for i in first.split())
            assert float(fields['success'])==expect,(case,fields)
            if expect:assert float(fields['violation'])<=1e-6 and float(fields['status_code'])==0
            else:assert float(fields['status_code'])==4 and math.isinf(float(fields['violation']))
    print('PASS legacy/bounded native feasible case and infeasible first acceleration (no valid command)')

def test_shadow(root):
    cfg=config()
    for mapping,g in cfg['groups'].items():
        vals=[candidate(nominal(i,mapping),g) for i in range(45,106)]
        assert all(a>=b for a,b in zip(vals,vals[1:]))
        assert vals[0]>0>vals[-1]
        for s in (44,106):
            try:nominal(s,mapping)
            except ValueError:pass
            else:raise AssertionError('invalid servo')
    path=root/'run';path.mkdir();out=root/'shadow'
    (path/'summary.txt').write_text('state_estimator=hse2\nhse2_valid=1\nservo_mapping=legacy\nhse2_rows=100\nreason=completed\nstop_ack=1\nstationary_confirmed=1\n')
    (path/'tracking_control.csv').write_text('host_s\n0.2\n3.8\n')
    g=cfg['groups']['legacy'];r=.2*candidate(nominal(60,'legacy'),g)/.25
    with (path/'hse2.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['seq','host_s','servo','v120','raw_r','reject'])
        for i in range(100):w.writerow([i,.04*i,60,.2,r,0])
    result=process(path,out)
    assert result['control'] is False and result['diagnostics']['all']['samples']>50
    assert result['diagnostics']['all']['candidate_rmse_dps']<1e-10
    assert result['diagnostics']['all']['nominal_rmse_dps']>0
    try:process(path,out)
    except FileExistsError:pass
    else:raise AssertionError('overwrote output')
    print('PASS diagnostic-only mapping, monotonicity, domains, delayed response, no overwrite')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--probe',type=Path,default=Path('build/v1159_solver_probe'));a=p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);test_solver(a.probe.resolve(),root);test_shadow(root)
