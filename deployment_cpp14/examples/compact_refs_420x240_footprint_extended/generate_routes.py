import numpy as np
def cumulative_trapezoid(y, x, initial=0):
    return np.r_[initial, initial + np.cumsum((y[1:]+y[:-1])*np.diff(x)/2)]
import math, csv, json, argparse
from pathlib import Path
W,H=4.2,2.4
FRONT,REAR,WIDTH=.35,.20,.25
BODY=np.array([[FRONT,WIDTH/2],[FRONT,-WIDTH/2],[-REAR,WIDTH/2],[-REAR,-WIDTH/2]])
TAIL=.20
PAD=.05
YERR=.15
def straight(L): return (L,0.,0.)
def turn(angle,r, ramp=.28, r2=None):
    # cosine ramp with continuous curvature and derivative
    sgn=np.sign(angle); k0=sgn/r; k1=sgn/(r if r2 is None else r2)
    middle=(abs(np.deg2rad(angle))-ramp*(abs(k0)+abs(k1))/2)/((abs(k0)+abs(k1))/2)
    if middle<=0: raise ValueError("turn too short")
    return [(ramp,0,k0),(middle,k0,k1),(ramp,k1,0)]
def curve(seg,step=.01):
    l=np.array([t[0] for t in seg]); end=l.cumsum(); start=np.r_[0,end[:-1]]; s=np.linspace(0,end[-1],int(np.ceil(end[-1]/step))+1)
    k=np.zeros_like(s)
    for (L,k0,k1),a,b in zip(seg,start,end):
        m=(s>=a)&(s<=b); u=(s[m]-a)/L
        k[m]=k0+(k1-k0)*(.5-.5*np.cos(np.pi*u))
    psi=cumulative_trapezoid(k,s,initial=0);x=cumulative_trapezoid(np.cos(psi),s,initial=0);y=cumulative_trapezoid(np.sin(psi),s,initial=0)
    return np.c_[s,x,y,psi,k]
def wiggle(length,k):
    # A smooth zero-net-heading lane displacement with left/right steering.
    return [(length*.25,0,k),(length*.50,k,-k),(length*.25,-k,0)]

def segments(name,p):
    if name=='A':
      r,a,between,entry,exit=p
      return [straight(entry),*turn(a,r),straight(between),*turn(-a,r),straight(exit)]
    if name=='B':
      r1,r2,t1,t2,mid,k,entry,exit,w1,w2=p
      return [straight(.32),*wiggle(entry,w1),*turn(t1,r1),*wiggle(mid,k),*turn(-t2,r2),*wiggle(exit,w2),straight(.32)]
    if name=='C':
      r1,r2,t1,t2,lmid,lentry,lexit,k1,k2,k3=p
      return [straight(.32),*wiggle(lentry,k1),*turn(t1,r1),*wiggle(lmid,k2),*turn(t2,r2),*wiggle(lexit,k3),straight(.32)]
    if name=='D':
      r1,r2,r3,r4,t1,t2,lmid,entry,exit,k1,k2=p
      return [straight(entry),*turn(-t1,r1,.28,r2),*wiggle(lmid,k1),*turn(t2,r3,.28,r4),*wiggle(exit,k2),straight(.32)]
    raise ValueError(f"Unknown route {name}")
def envelope(a,angle):
    p=a[:,1:3]@np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])
    yaw=a[:,3]+angle
    p=np.vstack([p,p[-1]+np.array([np.cos(yaw[-1]),np.sin(yaw[-1])])*TAIL])
    yaw=np.r_[yaw,yaw[-1]]
    # conservative pad for angular uncertainty via corner displacement <= radius * err
    guard=PAD+np.max(np.linalg.norm(BODY,axis=1))*YERR+.005
    co=np.cos(yaw)[:,None];si=np.sin(yaw)[:,None]
    xs=p[:,0,None]+co*BODY[:,0]-si*BODY[:,1]
    ys=p[:,1,None]+si*BODY[:,0]+co*BODY[:,1]
    lo=np.array([xs.min(),ys.min()])-guard;hi=np.array([xs.max(),ys.max()])+guard
    m=(np.array([W,H])-(hi-lo))/2
    return np.min(m),lo,hi,p,yaw

# Optimized once for the declared provisional envelope; fixed values for reproducibility.
# Last value is rigid-body heading offset in radians.
ROUTES = {
    'A_figure_eight': (0.73, 275, .90, .81, .38, 2.335),
    'B_hairpin_slalom': (0.789962, 0.731321, 214.401592, 214.796453, 1.165933, 1.176441, 1.971731, 1.999134, -0.440242, -1.094822, 0.122338),
    'C_open_racing': (0.837763, 0.777374, 198.045899, 204.721899, 1.605364, 2.305876, 1.938921, -0.857263, 0.856987, 0.851188, -0.414641),
    'D_spiral_slalom': (0.853986, 0.808077, 0.749782, 0.892134, 304.152746, 233.60402, 0.891709, 0.740532, 1.585307, -0.935046, 0.989432, 1.214487),
}
VREF = .20
L = .25
TS = .08
HEADER = "index,s_m,t_ref_s,vx_ref_mps,vy_ref_mps,psi_ref_rad,r_ref_radps,X_ref_m,Y_ref_m,kappa_1_per_m"
def generate(name, values, speed):
    # Sample curvature at <=1 mm for integration, then export at <=1 cm.
    fine = curve(segments(name[0], values[:-1]), .001)
    s = np.linspace(0, fine[-1,0], int(np.ceil(fine[-1,0]/.01))+1)
    a = np.column_stack([s,*[np.interp(s, fine[:,0], fine[:,j]) for j in range(1,5)]])
    # Include the virtual 0.20m prediction tail in the bounding calculation.
    margin,lo,hi,pts,yaw=envelope(a,values[-1])
    shift=(np.array([W,H])-lo-hi)/2
    pts+=shift
    angle=np.arctan(L*a[:,4])
    slew=np.max(np.abs(np.diff(angle)/np.diff(s)))*speed*TS
    if not (margin>=.05 and np.max(np.abs(a[:,4]))<=(1/(.75 if name[0]=='C' else .73))+1e-10 and np.max(np.abs(angle))<.39855286365003556
            and slew<=.12 and abs(a[0,4])<1e-10 and abs(a[-1,4])<1e-10):
        raise ValueError(f'Geometry check failed: {name}')
    # Avoid start/finish lying on a remote branch of a crossing route.
    # A deliberately retains its original geometry and is not subject to the new endpoint thresholds.
    start_nonlocal=float(np.min(np.linalg.norm(pts[:-1][s>.8]-pts[0],axis=1)))
    end_nonlocal=float(np.min(np.linalg.norm(pts[:-1][s<s[-1]-.8]-pts[-2],axis=1)))
    if name[0]!='A' and (start_nonlocal<.20 or end_nonlocal<.15):
        raise ValueError(f'Endpoint too close to remote branch: {name}')
    csv_data=np.column_stack([np.arange(len(s)),s,s/speed,np.full_like(s,speed),np.zeros_like(s),yaw[:-1],speed*a[:,4],pts[:-1],a[:,4]])
    center_margin=np.min(np.r_[pts.min(axis=0),np.array([W,H])-pts.max(axis=0)])
    return csv_data,dict(route=name,length_m=float(s[-1]),points=len(s),curve_max_1_m=float(np.max(abs(a[:,4]))),
        radius_min_m=float(1/np.max(abs(a[:,4]))),steer_max_deg=float(np.degrees(max(abs(angle)))),
        steer_slew_deg_per_80ms=float(np.degrees(slew)),steer_total_variation_deg=float(np.degrees(np.sum(np.abs(np.diff(angle))))),yaw_rate_max_radps=float(speed*np.max(abs(a[:,4]))),
        center_clearance_m=float(center_margin),reserved_clearance_m=float(margin),start_nonlocal_clearance_m=start_nonlocal,end_nonlocal_clearance_m=end_nonlocal,
        x0_m=float(pts[0,0]),y0_m=float(pts[0,1]),yaw0_deg=float(np.degrees(yaw[0])),
        end_x_m=float(pts[-2,0]),end_y_m=float(pts[-2,1]),vref_mps=speed)
def main():
    parser=argparse.ArgumentParser(description='Generate four offline CAD routes; no hardware access.')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--speed',type=float,choices=(.1,.2),default=VREF)
    args=parser.parse_args()
    if args.output.exists(): parser.error('Choose a new directory; never overwrite')
    args.output.mkdir(parents=True)
    report=[]
    for name, values in ROUTES.items():
        data,meta=generate(name,values,args.speed)
        np.savetxt(args.output/(name+'.csv'),data,delimiter=',',header=HEADER,comments='',fmt=['%d']+['%.10f']*9)
        report.append(meta)
    with (args.output/'geometry.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=report[0].keys());writer.writeheader();writer.writerows(report)
    (args.output/'assumptions.json').write_text(json.dumps(dict(map_m=[W,H],wheelbase_m=L,front_m=FRONT,rear_m=REAR,width_m=WIDTH,
        pose_slack_m=PAD,heading_slack_rad=YERR,tail_m=TAIL,sampling_padding_m=.005,
        scope='Provisional geometric check only; actual body dimensions and stopping distance must be verified'),indent=2)+'\n')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
