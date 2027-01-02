"""Report independent cross-validation, no hardware or approval marker access."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
p=argparse.ArgumentParser()
p.add_argument('results',type=Path)
args=p.parse_args()
d=pd.read_csv(args.results/'metrics.csv')
models=['logged','HSE2_geometry','HSE3_prior','LORO_xy_yaw']
labels=['Logged HSE2','HSE2 + geometry','HSE3 original','HSE3 recalibrated (LORO)']
routes=sorted(d.route.unique())
a=d.groupby(['route','model'])[['xy_cm','yaw_deg','end_cm']].mean()
assert not d.duplicated(['id','model']).any()
assert set(routes)==set("ABCD"), 'need all four routes for gate'
for route in routes:
    assert set(models)<=set(d[d.route==route].model)
# No hardware pass even if targets are met: this script only checks offline metrics.
checks=[]
for model in sorted(set(d.model)-{'logged','HSE2_geometry','simple_all_in_sample'}):
    for route in routes:
        v=a.loc[(route,model)]
        checks.append(dict(model=model,route=route,xy_cm=v.xy_cm,yaw_deg=v.yaw_deg,end_cm=v.end_cm,
                           xy_ok=v.xy_cm<=2.,yaw_ok=v.yaw_deg<=.7,end_ok=v.end_cm<=3.,
                           no_regression=v.xy_cm<=a.loc[(route,'HSE3_prior'),'xy_cm']))
g=pd.DataFrame(checks);g.to_csv(args.results/'offline_gate.csv',index=False)
print(g.groupby('model')[['xy_ok','yaw_ok','end_ok','no_regression']].all().to_string())
print('OFFLINE ONLY: no approval of real hardware.')
plt.rcParams.update({'font.size':11})
fig,axs=plt.subplots(1,2,figsize=(13,5.1),layout='constrained')
colors=['#9199a3','#2b78ad','#ef8b2c','#21856a']
for ax,key,title,unit,threshold in zip(axs,['xy_cm','yaw_deg'],['Position RMSE','Yaw RMSE'],['cm','deg'],[2,.7]):
    x=np.arange(len(routes))
    for i,(m,label) in enumerate(zip(models,labels)):
        v=[a.loc[(r,m),key] for r in routes]
        bars=ax.bar(x+(i-1.5)*.20,v,width=.19,color=colors[i],label=label)
        ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=8)
    ax.axhline(threshold,color='#8c3030',linestyle='--',linewidth=1,label='Offline target')
    ax.set_xticks(x,routes)
    ax.set_xlabel('Route');ax.set_ylabel(unit);ax.set_title(title)
    ax.set_ylim(0,ax.get_ylim()[1]*1.13);ax.grid(axis='y',alpha=.22);ax.spines[['top','right']].set_visible(False)
axs[0].legend(fontsize=8,loc='upper left')
fig.suptitle('HSE3 localization against independent AprilTag logs\nMean of per-run RMSE • 27 runs • LORO: entire route held out',fontsize=14)
fig.savefig(args.results/'cross_route_rmse.png',dpi=180)
