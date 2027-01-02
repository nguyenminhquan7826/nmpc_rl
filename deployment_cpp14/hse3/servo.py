"""Estimate an effective command-to-yaw lag. No feedback into the filter."""
import numpy as np

def diagnose(u, r, start, end, lag=None):
    v,rate,available,residual=r[3],r[4],r[7]>0,r[8]
    # V1155A model yaw rate = v * tan(delta) / wheelbase.
    curv=(rate-residual)/np.maximum(v,.08)
    k=(u>start+.6)&(u<end)&(v>.14)&available
    if k.sum()<100:
        raise ValueError('Not enough steering samples')
    lags=np.arange(0,.501,.02) if lag is None else np.array([lag])
    values=[]
    for l in lags:
        # command held between two reports
        j=np.searchsorted(u,u[k]-l,side='right')-1
        ok=(j>=0)&available[j]
        pred=curv[j[ok]]*v[k][ok]
        diff=np.degrees(rate[k][ok]-pred)
        values.append(np.sqrt(np.mean(diff**2)))
    return lags[np.argmin(values)],values[0],min(values)
