"""Synthetic squat-like data written in the Rehab-Pile on-disk format.

Only for checking that the pipeline runs end to end when the real archive is
not available. Class 1 ("incorrect") differs from class 0 by a hip-knee phase
lag, i.e. a coordination fault, with similar range of motion.

python -m erp_graph.synthetic --out data/synthetic
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

# 15 joints: 0 pelvis 1 spine 2 neck 3 head | 4-7 right hip,knee,ankle,toe |
# 8-11 left hip,knee,ankle,toe | 12-14 right shoulder,elbow,wrist
TREE = [[0, 1, 2, 3], [0, 4, 5, 6, 7], [0, 8, 9, 10, 11], [2, 12, 13, 14]]


def _fk(t, lag, amp, scale, rng, T):
    w = 2 * np.pi * 3 / T                           # 3 repetitions
    s = lambda ph: (1 - np.cos(w * t - ph)) / 2
    hip = amp[0] * s(0.0)
    knee = amp[1] * s(lag)
    ankle = amp[2] * s(0.5 * lag)
    trunk = 0.6 * hip + 0.05 * rng.standard_normal()
    pelvis_y = 1.0 * scale - 0.35 * scale * s(0.0)
    J = np.zeros((15, 3, T))
    J[0, 1] = pelvis_y

    def seg(a, b, length, ang):
        J[b, 0] = J[a, 0] + length * np.sin(ang)
        J[b, 1] = J[a, 1] + length * np.cos(ang)
        J[b, 2] = J[a, 2]

    seg(0, 1, 0.25 * scale, trunk)
    seg(1, 2, 0.25 * scale, trunk)
    seg(2, 3, 0.12 * scale, trunk)
    for h, k, a, toe, side in ((4, 5, 6, 7, 0.1), (8, 9, 10, 11, -0.1)):
        J[h] = J[0]
        J[h, 2] += side * scale
        thigh = np.pi - hip                         # pointing down, flexing forward
        J[k, 0] = J[h, 0] + 0.45 * scale * np.sin(thigh)
        J[k, 1] = J[h, 1] + 0.45 * scale * np.cos(thigh)
        J[k, 2] = J[h, 2]
        shank = thigh - knee
        J[a, 0] = J[k, 0] + 0.42 * scale * np.sin(-shank)
        J[a, 1] = J[k, 1] - 0.42 * scale * np.cos(shank)
        J[a, 2] = J[k, 2]
        J[toe] = J[a] + np.array([0.12 * scale, 0, 0])[:, None] + 0.0 * ankle
    J[12] = J[2]
    seg(12, 13, 0.3 * scale, np.pi * 0.6)
    seg(13, 14, 0.25 * scale, np.pi * 0.5)
    return J


def make(out, n_subjects=30, seq_per_subject=8, T=150, folds=5, seed=0):
    rng = np.random.default_rng(seed)
    X, y, score, subj = [], [], [], []
    for s in range(n_subjects):
        scale = rng.uniform(0.85, 1.15)
        base_amp = np.array([1.3, 1.9, 0.5]) * rng.uniform(0.8, 1.2)
        for q in range(seq_per_subject):
            bad = q % 2
            lag = rng.uniform(0.5, 1.1) if bad else abs(rng.normal(0, 0.12))
            amp = base_amp * rng.uniform(0.9, 1.1, 3)
            t = np.arange(T) * rng.uniform(0.9, 1.1)
            J = _fk(t, lag, amp, scale, rng, T)
            J += rng.normal(0, 0.01 * scale, J.shape)              # pose noise
            X.append(J.astype(np.float32))
            y.append(bad)
            score.append(float(np.clip(100 - 70 * lag + rng.normal(0, 3), 0, 100)))
            subj.append(s)
    X, y, score, subj = map(np.asarray, (X, y, score, subj))
    order = rng.permutation(n_subjects)
    for task, lab, name in (("classification", y, "SYNTH_clf_bn"), ("regression", score, "SYNTH_reg")):
        base = os.path.join(out, task, name)
        os.makedirs(base, exist_ok=True)
        info = {"length_TS": T, "n_joints": 15, "dim": 3, "kinematic_tree": TREE,
                "max_score_value": 100.0, "note": "synthetic, subject-wise folds"}
        json.dump(info, open(os.path.join(base, "info.json"), "w"))
        for k, test_subj in enumerate(np.array_split(order, folds)):
            te = np.isin(subj, test_subj)
            fd = os.path.join(base, f"fold{k}")
            os.makedirs(fd, exist_ok=True)
            for split, m in (("train", ~te), ("test", te)):
                np.save(os.path.join(fd, f"x_{split}_fold{k}.npy"), X[m])
                np.save(os.path.join(fd, f"y_{split}_fold{k}.npy"), lab[m])
    print(f"wrote {len(X)} sequences from {n_subjects} subjects to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--subjects", type=int, default=30)
    a = ap.parse_args()
    make(a.out, n_subjects=a.subjects)
