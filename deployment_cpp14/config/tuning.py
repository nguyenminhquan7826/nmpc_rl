#!/usr/bin/env python3
"""Edit the parameters below, then generate a fresh model (no hardware access).
Learning only: python config/tuning.py LR01 [--check]
Legacy Q/R tuning: python3 config/tuning.py --output models/T01.model
"""
import re
import argparse
import hashlib
import json
import math
from pathlib import Path

# ================= EDIT HERE =================
# State order: vx, vy, psi, yaw_rate, X, Y
Q = [12, 3, 120, 6, 153.75, 152.5]
# Input increment order: acceleration, steering
R = [15, 100]
Qf = [24, 6, 240, 12, 207.5, 207.5]

ACTOR_LR = 0.0001
ACTOR_FACTORS = [1, 1, 0.5, 0.5, 2, 2, 0.5, 0.5]
CRITIC_LR_BASE = 50000
CRITIC_FACTORS = [0.5, 0.5, 0.1, 0.05, 4, 4]
GAMMA = 0.98
# =============================================

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'hardware_inputs_stage34/Original_V20.model'
BASE_SHA = '549a6c087c0954aa69805015b6e39265dcf2a52f52098f9ffe80e449d7ad0fbe'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def parse(raw):
    lines = raw.decode('ascii').splitlines()
    if not lines or lines[0] != 'AC_MODEL_V1':
        raise ValueError('Invalid model header')
    fields = {}
    for line in lines[1:]:
        key, count, *tokens = line.split()
        values = tuple(map(float, tokens))
        if key in fields or int(count) != len(values) or not all(map(math.isfinite, values)):
            raise ValueError('Invalid field: ' + key)
        fields[key] = values
    return fields


def vector(name, vals, n):
    vals = tuple(map(float, vals))
    if len(vals) != n or not all(math.isfinite(x) and x > 0 for x in vals):
        raise ValueError(f'Invalid {name}: expected {n} finite positive values')
    return vals


def nominal(mu, lo, hi):
    return tuple(l + 0.5*(h-l)*(1+math.tanh(b)) for b,l,h in zip(mu,lo,hi))


# Settings for positional model names only. Legacy --output remains unchanged.
LEARNING_ACTOR_LR = 0.0005
LEARNING_GAMMA = 0.94


def make_model(raw, learning=False):
    if sha(raw) != BASE_SHA:
        raise ValueError('Base SHA256 mismatch: use the validated Original_V20.model')
    before = parse(raw)
    if learning:
        q, r, qf = before['fixed_q'], before['fixed_r'], before['fixed_qf']
    else:
        q, r, qf = vector('Q', Q, 6), vector('R', R, 2), vector('Qf', Qf, 6)
    w = q+r
    lo, hi = before['lower'], before['upper']
    pl, pu = before['critic_lower'], before['critic_upper']
    if not all(l < x < h for x,l,h in zip(w,lo,hi)):
        raise ValueError('Q/R must be strictly within original Actor bounds')
    if not all(l <= x <= h for x,l,h in zip(qf,pl,pu)):
        raise ValueError('Qf must be within original Critic bounds')
    if any(before['W_mu']):
        raise ValueError('Expected zero W_mu in Original V20; cannot recenter arbitrary trained policy')
    mu = before['b_mu']
    if w != before['fixed_q']+before['fixed_r']:
        mu = tuple(math.atanh(2*(x-l)/(h-l)-1) for x,l,h in zip(w,lo,hi))
    if not all(math.isclose(x,y,rel_tol=1e-12,abs_tol=1e-12) for x,y in zip(w,nominal(mu,lo,hi))):
        raise ValueError('Actor nominal mapping mismatch')
    actor, = vector('ACTOR_LR', [LEARNING_ACTOR_LR if learning else ACTOR_LR], 1)
    base, = vector('CRITIC_LR_BASE', [CRITIC_LR_BASE], 1)
    af = vector('ACTOR_FACTORS', ACTOR_FACTORS, 8)
    cf = vector('CRITIC_FACTORS', CRITIC_FACTORS, 6)
    rates = vector('critic_rates', [base*f for f in cf], 6)
    gamma = float(LEARNING_GAMMA if learning else GAMMA)
    if not math.isfinite(gamma) or not 0 < gamma < 1:
        raise ValueError('Require 0 < GAMMA < 1')
    target = dict(fixed_q=q, fixed_r=r, fixed_qf=qf, critic_p=qf,
                  b_mu=mu, actor_lr=(actor,), actor_factors=af,
                  critic_rates=rates, gamma=(gamma,))
    if learning:
        target = {k: target[k] for k in ('actor_lr','actor_factors','critic_rates','gamma')}
    lines = []
    for line in raw.decode('ascii').splitlines(keepends=True):
        key = line.split()[0]
        if key in target and before[key] != target[key]:
            v = target[key]
            ending = '\r\n' if line.endswith('\r\n') else '\n' if line.endswith('\n') else ''
            line = f'{key} {len(v)} ' + ' '.join(format(x,'.17g') for x in v) + ending
        lines.append(line)
    result = ''.join(lines).encode('ascii')
    after = parse(result)
    if after != {**before, **target}:
        raise ValueError('Unexpected model difference')
    changed = sorted(k for k in before if before[k] != after[k])
    meta = dict(source_sha256=sha(raw), model_sha256=sha(result),
                Q=q, R=r, Qf=qf, actor_nominal_qr=nominal(mu,lo,hi),
                actor_lr=actor, actor_factors=af, critic_lr_base=base,
                critic_factors=cf, critic_rates=rates, gamma=gamma,
                changed_fields=changed,
                scope='Model generation only; not PTY or ground validation')
    return result, meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name', nargs='?')
    p.add_argument('--check', action='store_true')
    p.add_argument('--output', type=Path)
    p.add_argument('--base', type=Path, default=BASE)
    a = p.parse_args()
    if bool(a.name) == bool(a.output):
        p.error('Supply a model name OR legacy --output')
    if a.name and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', a.name):
        p.error('Invalid model name')
    out = ROOT / 'models' / (a.name + '.model') if a.name else a.output
    manifest = out.with_suffix('.model.json')
    if out.suffix != '.model' or out.exists() or manifest.exists():
        p.error('Choose a new .model filename; existing files are never overwritten')
    try:
        data, meta = make_model(a.base.read_bytes(), learning=bool(a.name))
        meta['learning_only'] = bool(a.name)
        if a.check:
            print(json.dumps(meta, indent=2))
            return
    except (ValueError, OSError, KeyError, OverflowError) as e:
        p.error(str(e))
    out.parent.mkdir(parents=True, exist_ok=True)
    meta['source'] = str(a.base)
    with out.open('xb') as f:
        f.write(data)
    with manifest.open('x') as f:
        json.dump(meta, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(meta, indent=2))
    print('MODEL:', out)
    print('MODEL GENERATION: PASS (not a hardware test)')


if __name__ == '__main__':
    main()
