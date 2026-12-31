"""Post-run only, no camera or hardware connection. Never replace controller logs."""
from pathlib import Path
import argparse
import numpy as np
from validate_v1155b import read, corrected

def export(folder):
    h=read(folder/'hse2.csv')
    if (len(h)<2 or np.any(np.diff(h['host_s'])<=0) or
            np.any(np.diff(h['seq'])%2**32!=1)):
        raise ValueError('Incomplete HSE2 timeline')
    z=h['x']+1j*h['y']
    shadow=corrected(z,h['yaw'])
    data=np.c_[h['seq'],h['host_s'],z.real,z.imag,shadow.real,shadow.imag,h['yaw']]
    if not np.isfinite(data).all():
        raise ValueError('Nonfinite output')
    path=folder.with_name(folder.name+'_shadow1155b.csv')
    with path.open('x') as stream:
        np.savetxt(stream,data,delimiter=',',header='seq,host_s,x,y,shadow_x,shadow_y,yaw',comments='')
    print(path)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders',type=Path,nargs='+')
    for folder in parser.parse_args().folders:
        export(folder)
