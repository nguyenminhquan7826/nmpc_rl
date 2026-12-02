"""Recover evaluation initialization only, never claim original frozen bytes.

Source: four independent saved critic_adapt runs. Actor updates are disabled
in that mode. Compare all eight tensors exactly, validate provenance, discard
all learned P values, and initialize P from the original evaluation config.
No training, solver calls, serial access, or held-out adapted parameters.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

DEPLOY = Path(__file__).resolve().parents[1]
SOURCE = DEPLOY / "examples/research_v20"
DEFAULT_OUTPUT = DEPLOY / "results_v20/recovered_initial_heads"
ORIGINAL_SHA = "c2a6095ad34e77bbefada3c44758eda4638f34054e88e9b7cfcc617bdf1e6fa9"
SOURCE_COMMIT = "b03e8027482b9460c756c674149959d56dd839fd"
SOURCES = {
    "A_figure_eight": "d57e534e65777201afd3184b6a1f3392474b19ac",
    "B_hairpin_slalom": "4eeb6a60967ce718ade6a3a866afc5e70799b171",
    "C_open_racing": "5e4f0e4983db312dc4335c9ee27ebe3034402f67",
    "D_spiral_slalom": "7a12339689e72548f36ac3aaec493e0939fe2312"
}
SHAPES = dict(W1=(17,64), b1=(64,), W2=(64,64), b2=(64,),
              W_mu=(64,8), b_mu=(8,), W_sigma=(64,8), b_sigma=(8,))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_blob_sha(path):
    data = path.read_bytes()
    return hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()


def recover(out):
    if out.exists():
        raise FileExistsError("Use a new recovery output directory")
    configs = {}
    actors = {}
    original_learning = None
    for name, blob in SOURCES.items():
        root = SOURCE / name
        config = json.loads((root / "evaluation_config.json").read_text())
        learning = config["checkpoint_config"]
        if (config["checkpoint_sha256"] != ORIGINAL_SHA
                or config["settings"]["adapt_start"] != "initial_heads"
                or learning["gamma"] != .94
                or learning["N"] != 10
                or learning["Ts_s"] != .071
                or sha256(root / "reference.csv") != config["reference_sha256"]):
            raise ValueError("Unexpected v20 evaluation provenance: " + name)
        if original_learning is None:
            original_learning = learning
        elif learning != original_learning:
            raise ValueError("Learning configuration differs across routes")
        configs[name] = config
        src = root / "critic_adapt_seed0_source.npz"
        if git_blob_sha(src) != blob:
            raise ValueError("Source Git blob mismatch: " + name)
        with np.load(src, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"].item()))
            if (meta.get("adaptation_mode") != "critic_adapt"
                    or meta.get("adaptation_seed") != 0
                    or meta.get("adaptation_start") != "initial_heads"
                    or meta.get("adaptation_reference_sha256") != config["reference_sha256"]
                    or any(meta.get(k) != v for k, v in learning.items())):
                raise ValueError("Source checkpoint metadata mismatch: " + name)
            current = {}
            for key, shape in SHAPES.items():
                tensor = np.array(z["actor_" + key], dtype=np.float64, copy=True)
                if tensor.shape != shape or not np.isfinite(tensor).all():
                    raise ValueError("Invalid Actor tensor: " + key)
                current[key] = tensor
            if actors and any(not np.array_equal(actors[k], current[k]) for k in SHAPES):
                raise ValueError("Actor tensors differ between critic-only source runs")
            actors = current
    # The original evaluate_controller_modes.initialize_adaptation resets
    # output heads and P. Validate the archived heads, regenerate them from
    # the source evaluation rules, and never copy adapted Critic P.
    sys.path.insert(0, str(DEPLOY.parent / "nmpc_casadi"))
    from gaussian_weight_actor import GaussianWeightActor
    c = original_learning
    initial = GaussianWeightActor(
        np.random.default_rng(int(c["seed"])), np.array(c["initial_Q"]),
        np.array(c["initial_R"]), np.array(c["Q_lower"]), np.array(c["Q_upper"]),
        np.array(c["R_lower"]), np.array(c["R_upper"]),
        sigma_lower=c["sigma_lower"], sigma_initial=c["sigma_initial"],
        sigma_upper=c["sigma_upper"])
    for key in ("W_mu", "b_mu", "W_sigma", "b_sigma"):
        if not np.allclose(actors[key], initial.params[key], rtol=0, atol=1e-12):
            raise ValueError("Archived heads do not match initial_heads: " + key)
        actors[key] = initial.params[key].copy()
    metadata = dict(c, recovery_kind="v20_evaluation_initial_heads",
                    original_frozen_checkpoint_sha256=ORIGINAL_SHA,
                    recovery_source_commit=SOURCE_COMMIT,
                    recovery_source_git_blobs=SOURCES,
                    recovery_note="Actor hidden layers from unchanged critic-only runs; all adapted P discarded")
    out.mkdir(parents=True)
    ck = out / "checkpoint_recovered_initial_heads.npz"
    np.savez_compressed(ck, **{"actor_" + k: v for k,v in actors.items()},
                        critic_physical_P=np.array(c["initial_P"], dtype=float),
                        metadata=np.array(json.dumps(metadata)))
    recovered_sha = sha256(ck)
    for name, config in configs.items():
        config["checkpoint"] = str(ck.resolve())
        config["checkpoint_sha256"] = recovered_sha
        config["original_frozen_checkpoint_sha256"] = ORIGINAL_SHA
        config["recovery_kind"] = metadata["recovery_kind"]
        config["recovery_source_commit"] = SOURCE_COMMIT
        config["recovery_source_git_blobs"] = SOURCES
        (out / (name + "_evaluation_config.json")).write_text(
            json.dumps(config, indent=2) + "\n")
    (out / "recovery_manifest.json").write_text(json.dumps({
        "status": "Reconstructed evaluation initialization; NOT original frozen checkpoint",
        "source_commit": SOURCE_COMMIT,
        "source_git_blobs": SOURCES,
        "original_frozen_checkpoint_sha256": ORIGINAL_SHA,
        "recovered_checkpoint_sha256": recovered_sha,
        "actor_tensors_equal_across_routes": list(SHAPES),
        "retained_trained_tensors": ["W1", "b1", "W2", "b2"],
        "P_initial": c["initial_P"], "gamma": c["gamma"],
        "heads_reset": True, "adapted_P_used": False,
        "validated_by_rollout": False
    }, indent=2) + "\n")
    print("Recovered evaluation initialization:", ck)
    print("SHA256:", recovered_sha)
    print("Gamma:", c["gamma"], "P initial:", c["initial_P"])
    print("All four source Actors equal; adapted P discarded.")
    print("Run research parity before claiming reproduction.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    a = p.parse_args()
    recover(a.output)
