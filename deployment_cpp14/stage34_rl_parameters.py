#!/usr/bin/env python3
"""Create an independent model from the original Stage31C V20, without touching hardware.
Only actor_lr, critic_rates and gamma can change. Run from deployment_cpp14.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

BASE_SHA = '549a6c087c0954aa69805015b6e39265dcf2a52f52098f9ffe80e449d7ad0fbe'
BASE = Path('hardware_inputs_stage33/V20.model')
FACTORS = (0.5, 0.5, 0.1, 0.05, 4., 4.)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def parse(data):
    lines = data.decode('ascii').splitlines()
    if not lines or lines[0] != 'AC_MODEL_V1':
        raise ValueError('Invalid AC_MODEL_V1 header')
    fields = {}
    for line in lines[1:]:
        key, count, *vals = line.split()
        if key in fields or int(count) != len(vals):
            raise ValueError('Invalid field: ' + key)
        fields[key] = tuple(map(float, vals))
    return fields

def make_model(raw, actor, critic, gamma):
    if sha(raw) != BASE_SHA:
        raise ValueError('Base hash mismatch; use the verified original V20.model')
    if not all(math.isfinite(x) for x in (actor, critic, gamma)):
        raise ValueError('Parameters must be finite')
    if actor <= 0 or critic <= 0 or not 0 < gamma < 1:
        raise ValueError('Require actor/critic LR > 0 and 0 < gamma < 1')
    before = parse(raw)
    rates = tuple(critic*f for f in FACTORS)
    if not all(math.isfinite(x) and x > 0 for x in rates):
        raise ValueError('Invalid per-state critic rate')
    target = {'actor_lr': (actor,), 'critic_rates': rates, 'gamma': (gamma,)}
    lines = []
    for line in raw.decode('ascii').splitlines(keepends=True):
        key = line.split()[0]
        if key in target and before[key] != target[key]:
            vals = target[key]
            newline = '\r\n' if line.endswith('\r\n') else '\n' if line.endswith('\n') else ''
            line = f'{key} {len(vals)} ' + ' '.join(format(x, '.17g') for x in vals) + newline
        lines.append(line)
    data = ''.join(lines).encode('ascii')
    after = parse(data)
    expected = {**before, **target}
    if after != expected:
        raise ValueError('Unexpected model difference')
    changed = sorted(k for k in before if before[k] != after[k])
    return data, changed, after

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, default=BASE)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--actor-lr', type=float, default=.0005)
    p.add_argument('--critic-lr', type=float, default=50000.)
    p.add_argument('--gamma', type=float, default=.94)
    a = p.parse_args()
    raw = a.base.read_bytes()
    data, changed, m = make_model(raw, a.actor_lr, a.critic_lr, a.gamma)
    if a.output.suffix != '.model': p.error('--output must end in .model')
    manifest = a.output.with_suffix('.model.json')
    if a.output.exists() or manifest.exists(): p.error('Output already exists; choose a new name')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    meta = {'source': str(a.base), 'source_sha256': sha(raw), 'model_sha256': sha(data),
            'actor_lr': a.actor_lr, 'critic_lr_base': a.critic_lr, 'critic_rates': list(m['critic_rates']),
            'gamma': a.gamma, 'initial_sigma': .1, 'changed_fields': changed,
            'scope': 'Model generation only; not hardware validation'}
    with a.output.open('xb') as f: f.write(data)
    with manifest.open('x') as f: json.dump(meta, f, indent=2); f.write('\n')
    print(json.dumps(meta, indent=2))
    print('MODEL:', a.output)
    print('MODEL GENERATION: PASS (not a hardware test)')

if __name__ == '__main__': main()
