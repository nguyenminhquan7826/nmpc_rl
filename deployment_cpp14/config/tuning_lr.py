"""Save in deployment_cpp14/config/ and run python config/tuning_lr.py."""
# ===== CHỈNH THÔNG SỐ TẠI ĐÂY =====
NAME = 'LR01'  # Đổi tên cho mỗi lần thử mới
ACTOR_LR = 0.0005
ACTOR_FACTORS = [1, 1, 0.5, 0.5, 2, 2, 0.5, 0.5]  # vx, vy, psi, r, X, Y, a, delta
CRITIC_LR_BASE = 50000
CRITIC_FACTORS = [0.5, 0.5, 0.1, 0.05, 4, 4]  # vx, vy, psi, r, X, Y
GAMMA = 0.94
# ==================================
import argparse, hashlib, json, math, re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    src = root / 'hardware_inputs_stage34/Original_V20.model'
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', NAME):
        parser.error('Invalid NAME')
    if len(ACTOR_FACTORS)!=8 or len(CRITIC_FACTORS)!=6:
        parser.error('Expected 8 Actor factors and 6 Critic factors')
    rates = [CRITIC_LR_BASE*x for x in CRITIC_FACTORS]
    fields = dict(actor_lr=[ACTOR_LR],actor_factors=ACTOR_FACTORS,critic_rates=rates,gamma=[GAMMA])
    if GAMMA>1 or not all(math.isfinite(x) and x>0 for x in [CRITIC_LR_BASE,*CRITIC_FACTORS,*sum(fields.values(),[])]):
        parser.error('Use finite positive numbers and gamma <= 1')
    raw = src.read_bytes()
    sha = lambda b: hashlib.sha256(b).hexdigest()
    if sha(raw.replace(b'\r\n',b'\n')) != '549a6c087c0954aa69805015b6e39265dcf2a52f52098f9ffe80e449d7ad0fbe':
        parser.error('Original_V20 SHA256 mismatch; check source')
    lines = raw.splitlines(keepends=True)
    changes = []
    for key, vals in fields.items():
        i, = [j for j,line in enumerate(lines) if line.split()[:1]==[key.encode()]]
        old = lines[i]
        if int(old.split()[1]) != len(vals):
            parser.error('Wrong dimension: '+key)
        if list(map(float,old.split()[2:])) != vals:
            changes.append(key)
            lines[i] = (' '.join([key,str(len(vals)),*map(str,vals)])).encode('ascii') + old[len(old.rstrip(b'\r\n')):]
    data = b''.join(lines)
    out = root / 'models' / (NAME+'.model')
    meta = out.with_suffix('.model.json')
    report = json.dumps(dict(name=NAME,settings=fields,critic_base=CRITIC_LR_BASE,critic_factors=CRITIC_FACTORS,changed_fields=changes,source_sha256=sha(raw),model_sha256=sha(data)),indent=2)
    print(report)
    if args.check:
        return
    out.parent.mkdir(exist_ok=True)
    created=[]
    try:
        for path, content in [(out,data),(meta,report.encode()+b'\n')]:
            with path.open('xb') as f:
                created.append(path)
                f.write(content)
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    print('Created:',out,meta)


if __name__ == '__main__':
    main()
