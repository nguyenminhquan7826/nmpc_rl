"""Central NMPC/RL configuration for V11 hardware models.

Edit per-mode overrides below, then inspect/export with restore_v11.py.
Editing this file alone does not write models or start the vehicle.
Actor network tensors always come from the pinned frozen checkpoint.
"""
from copy import deepcopy

# Native controller state and input order (not camera X,Y order).
STATE_ORDER = ("vx", "vy", "yaw", "yaw_rate", "x", "y")
INPUT_ORDER = ("longitudinal", "steering")
MODES = ("fixed", "actor_adapt", "critic_adapt", "full_adapt")
PROFILES = ("V11", "V11_LR50")

# Shared, original checkpoint-derived settings. Edit a mode below rather than
# this block for a single-mode experiment. Changes here affect both profiles.
COMMON = {
    "fixed_q": [12., 3., 50., 6., 100.75, 100.75],
    "fixed_r": [5., 10.],
    "fixed_qf": [120., 30., 500., 60., 1007.5, 1007.5],
    "critic_p": [120., 30., 500., 60., 1007.5, 1007.5],
    "lower": [6., 1.5, 7.5, 3., 50.375, 50.375, .3, 5.],
    "upper": [18., 4.5, 75., 9., 275.625, 288.75, 7.5, 24.],
    "critic_lower": [60., 15., 150., 30., 503.75, 503.75],
    "critic_upper": [360., 90., 750., 180., 19293.75, 20212.5],
    "sigma_bounds": [.02, .3],
    "actor_factors": [1., 1., .5, .5, 2., 2., .5, .5],
    "critic_lr_factors": [.5, .5, .1, .2, 4., 4.],
    "mu_reg": [.001, 2.],
    "critic_mode": 0,  # semi-gradient
    "horizon": 1,
    "design": 0,
    "train_length": 7.97848491,
}

# All four modes are explicitly and independently editable.
# critic_p="checkpoint": trained six-element P, not fixed_qf.
# critic_p="fixed_qf": initial P follows the fixed terminal cost.
# Fixed has no learning; its LR/gamma are serialized for model compatibility.
V11 = {
    "fixed": {
        "actor_lr": 1e-5, "critic_lr": 60., "gamma": .91,
        # Q, Qf: vx, vy, yaw, yaw_rate, x, y. R: longitudinal, steering.
        "fixed_q": [12., 3., 50., 6., 100.75, 100.75],
        "fixed_r": [5., 10.],
        "fixed_qf": [120., 30., 500., 60., 130., 130.],
        "critic_p": "fixed_qf",
        "critic_lower": [60., 15., 150., 30., 130., 130.],
    },
    "actor_adapt": {
        "actor_lr": 1e-5, "critic_lr": 60., "gamma": .91,
        # Network Q/R. Frozen terminal P follows this mode's fixed_qf.
        "fixed_qf": [120., 30., 500., 60., 1007.5, 1007.5],
        "critic_p": "fixed_qf",
    },
    "critic_adapt": {
        "actor_lr": 1e-5, "critic_lr": 60., "gamma": .91,
        "fixed_q": [12., 3., 50., 6., 100.75, 100.75],
        "fixed_r": [5., 10.],
        "critic_p": "checkpoint",
    },
    "full_adapt": {
        "actor_lr": 1e-5, "critic_lr": 60., "gamma": .91,
        "critic_p": "checkpoint",
    },
}

# Historical LR50 comparison is independent of V11 per-mode overrides.
V11_LR50 = {
    "fixed": {"actor_lr": 1e-5, "critic_lr": 50., "gamma": .94,
              "critic_p": "fixed_qf"},
    "actor_adapt": {"actor_lr": 1e-5, "critic_lr": 50., "gamma": .94},
    "critic_adapt": {"actor_lr": 1e-5, "critic_lr": 50., "gamma": .94,
                     "critic_p": "checkpoint"},
    "full_adapt": {"actor_lr": 1e-5, "critic_lr": 50., "gamma": .94,
                   "critic_p": "checkpoint"},
}

CONFIG = {"V11": V11, "V11_LR50": V11_LR50}

def mode_config(profile, mode):
    """Return an independent configuration, rejecting misspelled keys."""
    if mode not in CONFIG[profile]:
        raise ValueError(f"Missing mode {profile}/{mode}. Keep all four modes.")
    overrides = CONFIG[profile][mode]
    unknown = set(overrides) - set(COMMON) - {"actor_lr", "critic_lr", "gamma"}
    if unknown:
        raise ValueError(f"Unknown settings for {profile}/{mode}: {sorted(unknown)}")
    return deepcopy({**COMMON, **overrides})
