"""Read only host monotonic durations. No inference of one-way UART delay."""
import csv
import json
import math
import sys
from pathlib import Path


def describe(values):
    v=sorted(1000*x for x in values)
    if not v:
        return None
    if v[0]<-1e-6 or not all(map(math.isfinite,v)):
        raise ValueError('invalid timestamp order')
    return dict(n=len(v),p50=v[(len(v)-1)//2],p99=v[math.ceil(.99*len(v))-1],maximum=v[-1])


def analyze(folder):
    def rows(name):
        with (folder/name).open() as f:
            return [{k:float(v) for k,v in row.items()} for row in csv.DictReader(f)]
    data=rows('packet_times.csv')
    if not data:
        raise ValueError('empty packet timing log')
    report={}
    for a,b in [('rx','parse'),('parse','filter'),('filter','decision'),
                ('decision','feedback'),('solve_start','solve_end'),
                ('solve_end','tx'),('rx','tx')]:
        report[a+'_to_'+b]=describe(r[b]-r[a] for r in data if r[b] and r[a])
    active=[r for r in data if r['deadline']]
    report['tracking_rx_gap']=describe(b['rx']-a['rx'] for a,b in zip(active,active[1:]))
    report['late_rx_seq']=[int(r['seq']) for r in active if r['rx']>r['deadline']]
    report['late_processing_seq']=[int(r['seq']) for r in active if r['rx']<=r['deadline']<r['decision']]
    if (folder/'pty_sender.csv').exists():
        sender=rows('pty_sender.csv')
        report['pty_sender_late']=describe(max(0,r['before']-r['due']) for r in sender)
        report['pty_write']=describe(r['after']-r['before'] for r in sender)
    print('Timing in ms',json.dumps(report,ensure_ascii=False))
    (folder/'timing_audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


if __name__=='__main__':
    for path in sys.argv[1:]:
        analyze(Path(path))
