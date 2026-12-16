#!/usr/bin/env python3
"""Verify committed four-mode TRAIN transfer against the actual NPZ/history.
Runs on Windows or Linux with NumPy; no CasADi, UART, build or hardware.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SHAPES = dict(W1=(17, 64), b1=(64,), W2=(64, 64), b2=(64,),
              W_mu=(64, 8), b_mu=(8,), W_sigma=(64, 8), b_sigma=(8,))


def blob_sha(path, expected=None, text=False):
    raw = path.read_bytes()
    def digest(data):
        return hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()
    original = digest(raw)
    # Windows core.autocrlf may convert checked-out text, never NPZ bytes.
    if text and expected is not None and original != expected:
        lf = digest(raw.replace(b"\r\n", b"\n"))
        if lf == expected:
            return lf
    return original


def read_model(path):
    lines = path.read_text(encoding="ascii").splitlines()
    if not lines or lines[0] != "AC_MODEL_V1":
        raise ValueError(f"Invalid model header: {path}")
    fields = {}
    for line in lines[1:]:
        key, n, *tokens = line.split()
        vals = np.array([float(x) for x in tokens])
        if key in fields or int(n) != len(vals) or not np.isfinite(vals).all():
            raise ValueError(f"Invalid field {key}: {path}")
        fields[key] = vals
    return fields


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify(root=ROOT):
    models = root / "models"
    manifest = json.loads((models / "T02_train_transfer.json").read_text())
    checkpoint = models / manifest["checkpoint"]
    history = models / manifest["P_source"]
    require(blob_sha(checkpoint) == manifest["checkpoint_git_blob"], "Checkpoint Git blob mismatch")
    require(blob_sha(history, manifest["P_source_git_blob"], text=True) == manifest["P_source_git_blob"], "History Git blob mismatch")
    base = read_model(models / manifest["baseline"])
    with np.load(checkpoint, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"].item()))
        require(meta["reference_role"] == "TRAIN_ONLY", "Not TRAIN-only checkpoint")
        require(int(meta["checkpoint_episode"]) + 1 == manifest["actor_episode_1based"],
                "Actor checkpoint episode mismatch")
        actor = {}
        for key, shape in SHAPES.items():
            tensor = data["actor_" + key]
            require(tensor.shape == shape and np.isfinite(tensor).all(), "Invalid Actor tensor " + key)
            actor[key] = tensor.ravel(order="C").copy()
        require(np.array_equal(data["critic_physical_P"], manifest["checkpoint_P_not_used"]),
                "Unexpected checkpoint P")
    actor.update(lower=np.r_[meta["Q_lower"], meta["R_lower"]],
                 upper=np.r_[meta["Q_upper"], meta["R_upper"]],
                 sigma_bounds=np.array([meta["sigma_lower"], meta["sigma_upper"]]),
                 train_length=np.array([meta["train_length_m"]]))
    with history.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == int(meta["episodes"]), "Incomplete TRAIN history")
    require([int(r["episode"]) for r in rows] == list(range(len(rows))),
            "Unexpected TRAIN episode sequence")
    require(int(rows[-1]["episode"]) + 1 == manifest["P_episode_1based"], "Not final TRAIN P")
    P = np.array([float(rows[-1][f"qf_final_{i}"]) for i in range(6)])
    require(np.array_equal(P, manifest["P_final"]), "Final P mismatch")
    require(np.all(P >= base["critic_lower"]) and np.all(P <= base["critic_upper"]),
            "Final TRAIN P outside deployment bounds")
    for mode, idx in (("fixed", 0), ("actor_adapt", 1), ("critic_adapt", 2), ("full_adapt", 3)):
        entry = manifest["models"][mode]
        path = models / entry["model"]
        require(blob_sha(path, entry["blob_sha"], text=True) == entry["blob_sha"], "Model Git blob mismatch: " + mode)
        expected = dict(base)
        if idx in (1, 3):
            expected.update(actor)
        if idx in (2, 3):
            expected["critic_p"] = P
        if idx:
            expected["transfer_init"] = np.array([idx])
        actual = read_model(path)
        require(actual.keys() == expected.keys(), "Model field mismatch: " + mode)
        for key, value in expected.items():
            require(np.array_equal(actual[key], value), f"{mode}: {key} mismatch")
        changed = sorted(k for k in actual if k not in base or not np.array_equal(actual[k], base[k]))
        require(changed == entry["changed_fields"], "Unrecorded model changes: " + mode)
        print(mode, path.name, "PASS", "P =", actual["critic_p"].tolist())
    print("Actor checkpoint: episode", manifest["actor_episode_1based"])
    print("Critic final history: episode", manifest["P_episode_1based"])
    print("TRAIN TRANSFER FILE VALIDATION: PASS (not a rollout or hardware test)")
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    verify(args.root.resolve())
