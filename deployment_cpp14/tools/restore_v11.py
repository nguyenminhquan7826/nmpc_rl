"""Build A-D native models from the pinned best training checkpoint, offline."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from controller_config import MODES, PROFILES, STATE_ORDER, INPUT_ORDER, mode_config

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results_v11_best/checkpoint_best_frozen.npz"
SHA = "5d26b4d186ea32856cb77895fe355e45ce1fad1e07cb23bff489e593a0bdae4e"
TENSORS = ("W1", "b1", "W2", "b2", "W_mu", "b_mu", "W_sigma", "b_sigma")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate(fields, index):
    """Mirror the C++ model constraints before any export, not a driving approval."""
    sizes = dict(lower=8, upper=8, sigma_bounds=2, critic_p=6, critic_lower=6,
                 critic_upper=6, fixed_q=6, fixed_r=2, fixed_qf=6, gamma=1,
                 actor_lr=1, critic_rates=6, actor_factors=8, mu_reg=2,
                 critic_mode=1, horizon=1, design=1, train_length=1)
    vals = {}
    for k, n in sizes.items():
        v = np.asarray(fields[k], dtype=float).ravel()
        require(v.size == n and np.isfinite(v).all(), f"Bad shape/value: {k}")
        vals[k] = v
    for k in ("lower", "critic_lower", "fixed_q", "fixed_r", "fixed_qf",
              "actor_lr", "critic_rates", "actor_factors", "train_length"):
        require((vals[k] > 0).all(), f"{k} must be positive")
    lo, hi = vals["lower"], vals["upper"]
    pl, pu = vals["critic_lower"], vals["critic_upper"]
    require((hi > lo).all() and (pu > pl).all(), "Invalid bounds")
    for k in ("fixed_qf", "critic_p"):
        for i, x in enumerate(vals[k]):
            require(pl[i] <= x <= pu[i],
                    f"{k}[{i}] ({STATE_ORDER[i]})={x:g} outside "
                    f"critic_lower/upper [{pl[i]:g}, {pu[i]:g}]")
    if index not in (1, 3):
        qr = np.concatenate((vals["fixed_q"], vals["fixed_r"]))
        for i, x in enumerate(qr):
            key = f"fixed_q[{i}]" if i < 6 else f"fixed_r[{i-6}]"
            require(lo[i] < x < hi[i],
                    f"{key} ({(STATE_ORDER + INPUT_ORDER)[i]})={x:g} "
                    f"must be strictly inside ({lo[i]:g}, {hi[i]:g})")
    require(0 < vals["gamma"][0] <= 1, "Invalid gamma")
    require(0 < vals["sigma_bounds"][0] < vals["sigma_bounds"][1], "Invalid sigma bounds")
    require(vals["mu_reg"][0] >= 0 and vals["mu_reg"][1] > 0, "Invalid mu regularization")
    for k, a, b in (("critic_mode", 0, 1), ("horizon", 1, 10000), ("design", 0, 1)):
        v = vals[k][0]
        require(a <= v <= b and v == int(v), f"Invalid {k}")


def model_fields(profile):
    if profile not in PROFILES:
        raise ValueError(profile)
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected V11 checkpoint")
    with np.load(SOURCE, allow_pickle=False) as z:
        m = json.loads(z["metadata"].item())
        tensors = {k: z["actor_" + k] for k in TENSORS}
        trained = z["critic_physical_P"]
    if m["critic_update_mode"] != "semi_gradient":
        raise ValueError("Expected TD(0) semi-gradient")
    for index, mode in enumerate(MODES):
        try:
            c = mode_config(profile, mode)
            p = c["critic_p"]
            if isinstance(p, str):
                require(p in ("checkpoint", "fixed_qf"), "Unknown critic P source")
                p = trained if p == "checkpoint" else c["fixed_qf"]
            fields = dict(tensors,
                lower=c["lower"], upper=c["upper"], sigma_bounds=c["sigma_bounds"],
                critic_p=p, critic_lower=c["critic_lower"], critic_upper=c["critic_upper"],
                fixed_q=c["fixed_q"], fixed_r=c["fixed_r"], fixed_qf=c["fixed_qf"],
                gamma=c["gamma"], actor_lr=c["actor_lr"],
                critic_rates=c["critic_lr"] * np.array(c["critic_lr_factors"]),
                actor_factors=c["actor_factors"], mu_reg=c["mu_reg"],
                critic_mode=c["critic_mode"], horizon=c["horizon"], design=c["design"],
                train_length=c["train_length"])
            require(np.asarray(c["critic_lr_factors"]).shape == (6,)
                    and np.isfinite(c["critic_lr"]) and c["critic_lr"] > 0
                    and (np.asarray(c["critic_lr_factors"]) > 0).all(),
                    "Invalid critic LR/factors")
            if index:
                fields["transfer_init"] = index
            validate(fields, index)
        except (TypeError, ValueError, KeyError) as exc:
            raise ValueError(f"{profile}/{mode}: {exc}") from exc
        yield profile + "_" + mode + ".model", fields


def models(profile):
    for filename, fields in model_fields(profile):
        lines = ["AC_MODEL_V1"]
        for key, value in fields.items():
            a = np.asarray(value, dtype=float).ravel()
            if not np.isfinite(a).all():
                raise ValueError(key)
            lines.append(f"{key} {len(a)} " + " ".join(format(x, ".17g") for x in a))
        yield filename, "\n".join(lines) + "\n"


def all_models():
    # Generate/validate all modes before any file write.
    return dict(item for profile in PROFILES for item in models(profile))


def check_or_create(root, contents, check):
    # Verify all existing models first; old --check behavior remains fail-closed.
    for filename, content in contents.items():
        path = root / filename
        if path.exists() and path.read_bytes() != content.encode():
            raise SystemExit("Model mismatch: " + filename)
        if check and not path.exists():
            raise SystemExit("Missing " + filename)
    for filename, content in contents.items():
        path = root / filename
        if not path.exists():
            with path.open("x") as f:
                f.write(content)
        print(filename, "OK")


def contract(contents):
    """Render the exact V11 tunables. The launcher checks complete model bytes."""
    lines = ["// Generated by tools/restore_v11.py --apply. Do not edit.",
             "#pragma once", '#include "numeric_io.hpp"', "namespace deployment {",
             "inline const Numbers &expected_v11(const std::string &mode) {"]
    for mode in MODES:
        lines += [f'  if (mode == "{mode}") {{', '    static const Numbers fields{']
        for line in contents[f"V11_{mode}.model"].splitlines()[1:]:
            key, _, *values = line.split()
            if key not in TENSORS:
                lines.append('      {"' + key + '", {' + ', '.join(values) + '}},')
        lines += ['    };', '    return fields;', '  }']
    lines += ['  throw std::invalid_argument("Unknown V11 mode: " + mode);', '}', '}']
    return "\n".join(lines) + "\n"


def check_contract(root, contents):
    path = root.parent / "include/v11_config.generated.hpp"
    if not path.is_file() or path.read_bytes() != contract(contents).encode():
        raise SystemExit("Stale V11 C++ configuration. Run python3 tools/restore_v11.py --apply")


def apply_models(root, contents, build):
    """Explicit offline update; invalidate PTY stamps before replacing models."""
    changed = [n for n, s in contents.items()
               if not (root/n).exists() or (root/n).read_bytes() != s.encode()]
    header = root.parent / "include/v11_config.generated.hpp"
    expected = contract(contents).encode()
    refresh = not header.is_file() or header.read_bytes() != expected
    if not changed and not refresh:
        print("All model bytes already match; no changes.")
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    backup = root.parent / "model_backups" / stamp
    backup.mkdir(parents=True, exist_ok=False)
    for n in contents:
        p = root/n
        if p.exists():
            (backup/n).write_bytes(p.read_bytes())
    if header.is_file():
        (backup/header.name).write_bytes(header.read_bytes())
    # Remove both old validation markers before changing any live file.
    for name in ("hse2_pty.sha256", "hse2_hardware_pty.sha256", "hse2_x2_pty.sha256"):
        (build/name).unlink(missing_ok=True)
    for mode in MODES:
        (build/f"hse2_x2_{mode}_pty.sha256").unlink(missing_ok=True)
        (build/f"hse2_1155a_{mode}_pty.sha256").unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix=".model_stage_", dir=root) as temp:
        for n in changed:
            (Path(temp)/n).write_text(contents[n])
        for n in changed:
            os.replace(Path(temp)/n, root/n)
        if refresh:
            header.parent.mkdir(exist_ok=True)
            staged = Path(temp)/header.name
            staged.write_bytes(expected)
            os.replace(staged, header)
            changed.append(header.name)
    check_contract(root, contents)
    check_or_create(root, contents, True)
    print("Previous models:", backup)
    print("Updated:", ", ".join(changed))
    print("PTY approval removed. Re-run offline validation before hardware; do not bypass gates.")


def show(profile):
    rows = {}
    for filename, fields in model_fields(profile):
        mode = filename[len(profile)+1:-6]
        c = mode_config(profile, mode)
        rows[mode] = {k: np.asarray(v).tolist() for k, v in fields.items() if k not in TENSORS}
        rows[mode]["critic_lr"] = c["critic_lr"]
        rows[mode]["critic_lr_factors"] = c["critic_lr_factors"]
        rows[mode]["effective_qr_source"] = "fixed_q/fixed_r" if mode in ("fixed", "critic_adapt") else "pretrained_actor"
        rows[mode]["effective_qf_source"] = "fixed_qf" if mode == "fixed" else "critic_p"
    print(json.dumps({"profile": profile, "state_order": STATE_ORDER, "input_order": INPUT_ORDER,
                      "modes": rows}, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true")
    action.add_argument("--show", choices=PROFILES)
    action.add_argument("--export-dir", type=Path, help="Generate candidates in a new separate directory")
    action.add_argument("--apply", action="store_true", help="Explicit offline replace, backup and invalidate PTY approval")
    args = parser.parse_args()
    if args.show:
        show(args.show)
    else:
        contents = all_models()
        if args.export_dir:
            out = args.export_dir.resolve()
            out.mkdir(parents=True, exist_ok=False)
            check_or_create(out, contents, False)
        elif args.apply:
            apply_models(ROOT/"models", contents, ROOT/"build")
        else:
            check_contract(ROOT/"models", contents)
            check_or_create(ROOT/"models", contents, args.check)
