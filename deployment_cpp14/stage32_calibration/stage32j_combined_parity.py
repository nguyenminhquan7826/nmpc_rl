#!/usr/bin/env python3
"""Stage32J: combine lateral-reset diagnostic with projected warm start and actuator mapping.
Offline only. Reuses the Stage32I clean scenario, metrics and controller models.
Install as a separate target; never modifies the hardware runner or existing C++ targets.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace
import stage32i_parity as parity

ROOT = Path(__file__).resolve().parents[1]
TARGET = 'route_controller_calibration_combined_parity'
PROFILES = {'reset_projected': 5, 'reset_mapped': 6}
MODELS = ['Fixed', 'V20', 'H09', 'H07']


def generate(src):
    def rep(old, new):
        nonlocal src
        if src.count(old) != 1:
            raise ValueError('Stage32I source anchor mismatch: ' + old)
        src = src.replace(old, new, 1)
    rep('integer(config,"parity_profile",0,4)',
        'integer(config,"parity_profile",0,6)')
    # Both new profiles already take the >=3 warm-start projection branch.
    if src.count('if (parity_profile >= 3)') != 1:
        raise ValueError('Missing unique warm-start projection branch')
    rep('if (success && parity_profile == 4) {',
        'if (success && (parity_profile == 4 || parity_profile == 6)) {')
    rep('if(parity_profile == 2) truth_next[1] = 0.;',
        'if(parity_profile == 2 || parity_profile == 5 || parity_profile == 6) truth_next[1] = 0.;')
    return src


def install(root):
    original = root / 'src/route_controller_calibration_parity.cpp'
    dst = root / 'src' / (TARGET + '.cpp')
    cm = root / 'CMakeLists.txt'
    src = generate(original.read_text())
    c = cm.read_text()
    anchor = '  target_link_libraries(route_controller_calibration_parity PRIVATE fixed_nmpc online_ac reference_path hardware_control)'
    block = (f'\n  add_executable({TARGET} src/{TARGET}.cpp)'
             f'\n  target_link_libraries({TARGET} PRIVATE fixed_nmpc online_ac reference_path hardware_control)')
    if c.count(anchor) != 1:
        raise ValueError('CMake anchor mismatch: Stage32I target required')
    if dst.exists() and dst.read_text() != src:
        raise ValueError('Refusing to overwrite differing source: ' + str(dst))
    if f'add_executable({TARGET} ' in c and block not in c:
        raise ValueError('Conflicting CMake target')
    dst.write_text(src)
    if block not in c:
        cm.write_text(c.replace(anchor, anchor + block, 1))
    print('Installed', dst)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    i = sub.add_parser('install')
    i.add_argument('--root', type=Path, default=ROOT)
    r = sub.add_parser('run')
    r.add_argument('--source', type=Path, required=True,
                   help='Stage32H clean baseline directory, not Stage32I output')
    r.add_argument('--output', type=Path, required=True)
    r.add_argument('--binary', type=Path, default=ROOT / 'build' / TARGET)
    r.add_argument('--models', nargs='+', choices=MODELS, default=MODELS)
    a = p.parse_args()
    if a.cmd == 'install':
        install(a.root.resolve())
        return 0
    if len(set(a.models)) != len(a.models):
        p.error('Duplicate model names')
    # Original Stage32I runner checks clean noise, nominal model, seed 201,
    # and writes trace, summary, model, manifest and per-trial metrics.
    # The legacy parity test has already passed in Stage32I; the two new
    # profiles are not expected to reproduce legacy trajectories.
    parity.TARGET = TARGET
    parity.PROFILES = PROFILES.copy()
    return parity.run(SimpleNamespace(source=a.source, output=a.output,
                                      binary=a.binary, models=a.models))


if __name__ == '__main__':
    raise SystemExit(main())
