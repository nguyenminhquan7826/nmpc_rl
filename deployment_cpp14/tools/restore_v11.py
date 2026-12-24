"""Build A-D native models from the pinned best training checkpoint, offline."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results_v11_best/checkpoint_best_frozen.npz"
SHA = "5d26b4d186ea32856cb77895fe355e45ce1fad1e07cb23bff489e593a0bdae4e"
MODES = ("fixed", "actor_adapt", "critic_adapt", "full_adapt")
TENSORS = ("W1", "b1", "W2", "b2", "W_mu", "b_mu", "W_sigma", "b_sigma")


def models(profile):
    if profile not in ("V11", "V11_LR50"):
        raise ValueError(profile)
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected V11 checkpoint")
    with np.load(SOURCE, allow_pickle=False) as z:
        m = json.loads(z["metadata"].item())
        tensors = {k: z["actor_" + k] for k in TENSORS}
        trained = z["critic_physical_P"]
    lr, gamma = m["critic_lr"], m["gamma"]
    if profile == "V11_LR50":
        # train-and-evaluation 1cd643a hyperparameters, same trained weights.
        lr, gamma = 50., .94
    if m["critic_update_mode"] != "semi_gradient":
        raise ValueError("Expected TD(0) semi-gradient")
    for index, mode in enumerate(MODES):
        fields = dict(tensors,
            lower=m["Q_lower"] + m["R_lower"], upper=m["Q_upper"] + m["R_upper"],
            sigma_bounds=[m["sigma_lower"], m["sigma_upper"]],
            critic_p=trained if index in (2, 3) else m["initial_P"],
            critic_lower=m["P_lower"], critic_upper=m["P_upper"],
            fixed_q=m["initial_Q"], fixed_r=m["initial_R"], fixed_qf=m["initial_P"],
            gamma=gamma, actor_lr=m["actor_lr"],
            critic_rates=lr * np.array(m["critic_p_lr_factors"]),
            actor_factors=m["actor_output_lr_factors"],
            mu_reg=[m["actor_mu_reg_coef"], m["actor_mu_reg_threshold"]],
            critic_mode=0, horizon=1, design=0, train_length=m["train_length_m"])
        if profile == "V11" and mode == "fixed":
            # Fixed does not learn. Its terminal cost still passes P validation.
            terminal = m["initial_P"][:4] + [130., 130.]
            fields.update(fixed_qf=terminal, critic_p=terminal,
                          critic_lower=m["P_lower"][:4] + [130., 130.])
        if index:
            fields["transfer_init"] = index
        lines = ["AC_MODEL_V1"]
        for key, value in fields.items():
            a = np.asarray(value, dtype=float).ravel()
            if not np.isfinite(a).all():
                raise ValueError(key)
            lines.append(f"{key} {len(a)} " + " ".join(format(x, ".17g") for x in a))
        yield profile + "_" + mode + ".model", "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for profile in ("V11", "V11_LR50"):
        for filename, content in models(profile):
            path = ROOT / "models" / filename
            if path.exists():
                if path.read_text() != content:
                    raise SystemExit("Model mismatch: " + filename)
            elif args.check:
                raise SystemExit("Missing " + filename)
            else:
                with path.open("x") as f:
                    f.write(content)
            print(filename, "OK")
