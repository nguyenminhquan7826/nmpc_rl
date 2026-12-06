#!/usr/bin/env python3
"""Offline TEL2 velocity audit. Reads files only; no serial/device access.
40/80 ms are candidate estimates, not inputs to the current controller.
"""
import argparse
import binascii
import csv
import math
from collections import deque
from pathlib import Path
from statistics import mean, pstdev

D = math.pi * 0.065 * (13 / 38) / (11 * 4 * 19)
MASK = (1 << 32) - 1
WINDOWS = (40, 80, 120, 160)

def udiff(a, b):
    return (a - b) & MASK

def sdiff(a, b):
    d = udiff(a, b)
    return d if d < (1 << 31) else d - (1 << 32)

def parse(line):
    s = line.strip()
    f = s.split(',')
    if len(f) != 29 or f[:2] != ['TEL', '2']:
        raise ValueError('not a complete TEL2 frame')
    if binascii.crc_hqx(s.rsplit(',', 1)[0].encode('ascii'), 0xffff) != int(f[-1], 16):
        raise ValueError('CRC mismatch')
    seq, tx, encseq, encms = map(int, f[2:6])
    ticks, delta = map(int, f[6:8])
    speed = float(f[8]); servo, pwm = map(int, f[9:11])
    dt = int(f[25]); imu = int(f[12])
    if any(not 0 <= n <= MASK for n in (seq, tx, encseq, encms, imu)):
        raise ValueError('timestamp/sequence range')
    if not -(1 << 31) <= ticks < (1 << 31) or not -32768 <= delta <= 32767:
        raise ValueError('count range')
    if not math.isfinite(speed) or not 0 < dt <= 100:
        raise ValueError('invalid speed/window')
    if int(f[18]) & 3 != 3 or int(f[26]) != 5 or int(f[27]) != 0:
        raise ValueError('sensor/status invalid')
    if udiff(tx, encms) > 100 or udiff(tx, imu) > 100:
        raise ValueError('stale sample')
    return dict(seq=seq, encseq=encseq, enc_ms=encms, ticks=ticks,
                delta=delta, raw_window_ms=dt, raw_speed=speed,
                count_speed=delta * D / (dt / 1000), servo=servo, pwm=pwm)

def audit(path):
    history = deque(maxlen=12); rows = []; invalid = 0; gaps = 0
    for line in path.read_text(errors='replace').splitlines():
        if not line.startswith('TEL,'):
            continue
        try:
            r = parse(line)
        except (ValueError, OverflowError, UnicodeError):
            invalid += 1; history.clear(); continue
        if history:
            prev = history[-1]
            # Do not synthesize missing telemetry, bridge reset, or reuse duplicates.
            if udiff(r['seq'], prev['seq']) != 1 or udiff(r['enc_ms'], prev['enc_ms']) != 40 or not 0 < udiff(r['encseq'], prev['encseq']) < (1 << 31):
                gaps += 1; history.clear()
        for w in WINDOWS:
            old = next((p for p in history if udiff(r['enc_ms'], p['enc_ms']) == w), None)
            r[f'v{w}'] = None if old is None else sdiff(r['ticks'], old['ticks']) * D / (w / 1000)
        # Observation flags only. Not a replacement for the full runtime guard.
        r['raw_guard_observed'] = int(0 <= r['raw_speed'] < .12 and 0 <= r['count_speed'] < .12 and abs(r['raw_speed'] - r['count_speed']) <= .005 and r['servo'] == 75 and r['pwm'] >= 0)
        history.append(r); rows.append(r)
    return rows, invalid, gaps

def load_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def compare(run, rows):
    cp = run / 'tracking_control.csv'; tp = run / 'tracking_transitions.csv'
    if not cp.exists() or not tp.exists():
        return
    controls = load_csv(cp); accepted = {int(r['command_seq']) for r in load_csv(tp)}
    lookup = {(r['seq'], r['enc_ms']): r for r in rows}
    print('\nProposal comparison (one-step longitudinal feasibility only; same logged previous input)')
    print('step | raw vx | v40 | v80 | previous a | raw margin | 40ms margin | 80ms margin')
    prev = None
    for c in controls:
        r = lookup.get((int(c['packet_seq']), int(c['enc_ms'])))
        if r is None:
            prev = None; continue
        def margin(v):
            if prev is None or v is None:
                return None
            return min(2., .1962 + (.0999 - v)/.08, prev + .2) - max(-2., prev - .2)
        def fmt(v): return '-' if v is None else f'{v:.6f}'
        print(' | '.join([c['proposal_index'], fmt(r['raw_speed']), fmt(r['v40']), fmt(r['v80']), fmt(prev), fmt(margin(r['raw_speed'])), fmt(margin(r['v40'])), fmt(margin(r['v80']))]))
        # Only use input confirmed by a completed transition, never rejected candidate.
        prev = float(c['applied0']) if int(c['planned_seq']) in accepted and c['applied0'] else None
    print('Negative margin = empty acceleration interval; positive margin does NOT prove full NMPC feasibility.')
    print('The calculation uses Stage16 constants: Ts=.08, drag=.1962, cap=.0999, a=±2, da=±.2.')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path, help='run directory, rx.log, or text containing complete TEL2 frames')
    p.add_argument('--out', type=Path, help='new CSV output file (must not exist)')
    args = p.parse_args()
    path = args.source / 'rx.log' if args.source.is_dir() else args.source
    rows, invalid, gaps = audit(path)
    if not rows:
        raise SystemExit('No valid TEL2 rows found')
    if args.out:
        with args.out.open('x', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f'valid_frames={len(rows)}, invalid_frames={invalid}, continuity_resets={gaps}')
    print(f'metres_per_count={D:.12f}')
    peak = max(rows, key=lambda r:r['raw_speed'])
    print('Highest reported raw speed:')
    print('seq | enc_ms | delta | raw_window_ms | raw_speed | v40 | v80 | v120 | v160 | pwm')
    for r in rows:
        if r['seq'] == peak['seq'] or abs(udiff(r['seq'], peak['seq'])) <= 2 or udiff(peak['seq'], r['seq']) <= 2:
            vals = [r[k] for k in ('seq','enc_ms','delta','raw_window_ms','raw_speed','v40','v80','v120','v160','pwm')]
            print(' | '.join('-' if v is None else f'{v:.6f}' if isinstance(v,float) else str(v) for v in vals))
    print('20 ms estimate: unavailable from 40 ms telemetry; needs consecutive MCU encoder samples.')
    if args.source.is_dir():
        compare(args.source, rows)
    print('Offline only; no PID, NMPC, firmware or safety setting changed.')

if __name__ == '__main__':
    main()
