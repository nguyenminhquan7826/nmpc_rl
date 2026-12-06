#!/usr/bin/env python3
"""Offline one-step NMPC re-solves of failed raised-wheel proposals.
No serial access, no motor commands. Reconstructed straight reference and warm
start; not an exact closed-loop replay. Uses the locally patched C++ probe.
"""
import argparse
import csv
import math
import subprocess
import tempfile
from pathlib import Path
from stage16_velocity_audit import audit, load_csv

def read_numbers(path):
    lines = path.read_text().splitlines()
    result = {}
    for line in lines[1:]:
        p = line.split()
        if not p:
            continue
        if len(p) != int(p[1]) + 2 or p[0] in result:
            raise ValueError(f'Invalid numeric field: {line}')
        result[p[0]] = [float(v) for v in p[2:]]
    return result

def write_input(path, cfg):
    with path.open('w') as f:
        f.write('FIXED_NMPC_V1\n')
        for k, v in cfg.items():
            f.write(f'{k} {len(v)} ' + ' '.join(map(str, v)) + '\n')

def run_probe(exe, cfg, folder, name):
    inp, out = folder / (name + '.in'), folder / (name + '.out')
    write_input(inp, cfg)
    p = subprocess.run([str(exe), str(inp), str(out)], capture_output=True,
                       text=True, timeout=15)
    if p.returncode not in (0, 2) or not out.exists():
        raise RuntimeError(f'probe error {p.returncode}: {p.stderr}')
    res = read_numbers(out)
    ok = res['success'] == [1.]
    if ok != (p.returncode == 0):
        raise RuntimeError('probe exit/status disagreement')
    return ok, res, p.stderr.strip()

def compare_run(run, exe):
    cfg0 = read_numbers(run / 'settings.txt')
    n, ts = int(cfg0['N'][0]), cfg0['Ts'][0]
    drag = cfg0['model'][6] * cfg0['model'][7]
    ref = load_csv(run / 'reference.csv')
    if not ref or any(abs(float(r[k])) > 1e-9 for r in ref for k in
                      ('vy_ref_mps','psi_ref_rad','r_ref_radps','Y_ref_m','kappa_1_per_m')):
        raise ValueError('Only straight x-axis references supported')
    if any(abs(float(r['vx_ref_mps']) - .1) > 1e-9 for r in ref):
        raise ValueError('Expected constant 0.1 m/s reference')
    if abs(ts - .08) > 1e-9:
        raise ValueError('Expected Stage16 Ts=80 ms')
    rows, invalid, gaps = audit(run / 'rx.log')
    lookup = {(r['seq'], r['enc_ms']):r for r in rows}
    controls = load_csv(run / 'tracking_control.csv')
    accepted = {int(r['command_seq']) for r in load_csv(run / 'tracking_transitions.csv')}
    print(f'\n=== {run.name} ===')
    print(f'valid_frames={len(rows)} invalid_frames={invalid} continuity_resets={gaps}')
    prev = None
    tested = 0
    with tempfile.TemporaryDirectory(prefix='stage16_resolve_') as tmp:
        for c in controls:
            if c['success'] == '0' and prev is not None:
                r = lookup.get((int(c['packet_seq']), int(c['enc_ms'])))
                if r is None:
                    raise ValueError('Failed proposal TEL2 unavailable')
                x = [float(c[f'state{i}']) for i in range(6)]
                if abs(x[0] - r['raw_speed']) > 1e-8:
                    raise ValueError('Raw velocity mismatch')
                xr = [float(c[f'reference{i}']) for i in range(6)]
                if abs(xr[0]-.1)>1e-9 or any(abs(xr[i])>1e-9 for i in (1,2,3,5)):
                    raise ValueError('Unexpected logged reference')
                if xr[4]+n*ts*xr[0] > float(ref[-1]['X_ref_m'])+1e-9:
                    raise ValueError('Reference near path end; reconstruction not valid')
                print(f'failed_proposal={c["proposal_index"]} previous_a={prev[0]:.9f}')
                for label, vx, capped in (
                    ('raw_unconstrained', x[0], False),
                    ('raw_10ms', x[0], True),
                    ('window_40ms', r['v40'], True),
                    ('window_80ms', r['v80'], True)):
                    if vx is None:
                        print(f'{label}: unavailable'); continue
                    cfg = {k:list(v) for k,v in cfg0.items()}
                    cfg['state'] = [vx] + x[1:]
                    cfg['previous'] = prev[:]
                    cfg['q'] = [float(c[f'Q{i}']) for i in range(6)]
                    cfg['r'] = [float(c[f'R{i}']) for i in range(2)]
                    cfg['qf'] = [float(c[f'P{i}']) for i in range(6)]
                    cfg['reference'] = [v for k in range(n+1) for v in
                                        [xr[0],0,0,0,xr[4]+k*ts*xr[0],0]]
                    cfg['guess'] = cfg['reference'][6:] + [drag,0.]*n
                    cap = drag + (.0999-vx)/ts
                    if capped:
                        cfg['first_accel_upper'] = [cap]
                    ok, res, err = run_probe(exe,cfg,Path(tmp),label)
                    lo = max(cfg['input_lower'][0], prev[0]+cfg['du_lower'][0])
                    if capped and cap < lo and ok:
                        raise RuntimeError('Probe ignored infeasible first_accel_upper: rebuild local patch')
                    print(f'{label}: vx={vx:.6f} success={int(ok)} status={res["solver_status_code"][0]:.0f} violation={res["max_violation"][0]:.3g}')
                    if ok:
                        a, steer = res['control']
                        cmd = vx+(a-drag)*ts
                        raw_cmd = x[0]+(a-drag)*ts
                        print(f'  a={a:.9f} da={a-prev[0]:.9f} steering_rad={steer:.9f} candidate_speed={cmd:.9f} raw_based_speed={raw_cmd:.9f}')
                        if capped and (a > cap+1e-6 or not 0 <= cmd <= .1):
                            raise RuntimeError('Constrained result exceeds expected cap')
                    elif err:
                        print(f'  {err}')
                tested += 1
            prev = ([float(c['applied0']),float(c['applied1'])]
                    if int(c['planned_seq']) in accepted and c['applied0'] else None)
    print(f'failed_proposals_tested={tested}')
    if not tested:
        raise ValueError('No failed proposal with confirmed previous input')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', nargs='+', type=Path)
    p.add_argument('--probe', type=Path, default=Path('build/fixed_nmpc_probe'))
    a = p.parse_args()
    exe = a.probe.resolve()
    if not exe.is_file():
        p.error('missing built fixed_nmpc_probe')
    for run in a.runs:
        compare_run(run, exe)
    print('\nOffline only. Candidate speed uses the selected estimate; raw_based_speed shows the difference if the existing raw mapping is retained.')
    print('Success is full-horizon solver feasibility for reconstructed inputs only, not proof of closed-loop performance or authorization to run motor.')

if __name__ == '__main__':
    main()
