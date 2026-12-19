#!/usr/bin/env python3
"""Draw the four maps with nominal swept vehicle envelope, start, finish and tail."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from generate_routes import BODY, TAIL, W, H, ROUTES
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--references',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():p.error('Choose a new output')
    fig,axs=plt.subplots(2,2,figsize=(12,7.7))
    for ax,name in zip(axs.ravel(),ROUTES):
        d=np.genfromtxt(args.references/(name+'.csv'),delimiter=',',names=True)
        x,y,psi=d['X_ref_m'],d['Y_ref_m'],d['psi_ref_rad']
        ax.add_patch(Rectangle((0,0),W,H,fill=False,lw=1.8,ec='#242424'))
        theta=psi[-1];xt=x[-1]+TAIL*np.cos(theta);yt=y[-1]+TAIL*np.sin(theta)
        for X,Y,t in zip(np.r_[x[::3],x[-1],xt],np.r_[y[::3],y[-1],yt],np.r_[psi[::3],psi[-1],theta]):
            pts=BODY@np.array([[np.cos(t),np.sin(t)],[-np.sin(t),np.cos(t)]])+[X,Y]
            ax.add_patch(Polygon(pts,closed=True,fc='#68aadd',ec='none',alpha=.09))
        ax.plot(x,y,color='#145c9e',lw=2)
        ax.plot([x[-1],xt],[y[-1],yt],'--',color='#7b8893',lw=1.5)
        ax.scatter(x[0],y[0],s=43,c='#159447',zorder=5);ax.scatter(x[-1],y[-1],s=43,c='#c13a37',marker='s',zorder=5)
        for j in [int(len(x)*f) for f in (.15,.40,.65,.85)]:
            ax.annotate('',xy=(x[j+3],y[j+3]),xytext=(x[j-3],y[j-3]),arrowprops={'arrowstyle':'-|>','color':'#145c9e','lw':1.3})
        ax.set_title(name.replace('_',' ')+'  |  '+f'{d["s_m"][-1]:.2f} m')
        ax.set_aspect('equal');ax.set_xlim(-.1,4.3);ax.set_ylim(-.1,2.5)
        ax.set_xticks(np.arange(0,4.21,.6));ax.set_yticks(np.arange(0,2.4+.01,.6));ax.grid(alpha=.28)
        ax.set_xlabel('X (m)');ax.set_ylabel('Y (m)')
    fig.suptitle('420 × 240 cm — candidate test trajectories',fontsize=16)
    fig.text(.5,.015,'Green: start   |   Red: finish   |   Blue shading: assumed vehicle footprint   |   Dashed: reserved 0.20 m tail',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.045,1,.95));fig.savefig(args.output,dpi=180)
if __name__=='__main__':main()
