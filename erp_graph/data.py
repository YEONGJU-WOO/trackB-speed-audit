"""Rehab-Pile loading in the benchmark's own on-disk format.

Layout (as created by the official get_datasets.sh / our download script):
    <root>/<task>/<dataset_name>/info.json
    <root>/<task>/<dataset_name>/fold<k>/x_train_fold<k>.npy  (and y_train, x_test, y_test)

Folds are the benchmark's predefined cross-subject splits (5-fold cross-subject
or leave-one-subject-out). We never re-split, so no subject appears in both
train and test of a fold.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass

import numpy as np


@dataclass
class Fold:
    name: str
    task: str            # "classification" | "regression"
    fold: int
    x_train: np.ndarray  # (N, J, D, T) raw coordinates
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    info: dict
    classes: np.ndarray | None = None   # original label values (classification)
    max_score: float = 1.0              # regression scale

    @property
    def n_joints(self) -> int:
        return self.x_train.shape[1]

    @property
    def kinematic_tree(self) -> list[list[int]]:
        return self.info.get("kinematic_tree", [])


def read_info(path: str) -> dict:
    with open(path) as f:
        txt = f.read()
    # info.json files in the archive sometimes contain trailing commas.
    txt = re.sub(r",\s*([\]}])", r"\1", txt)
    txt = re.sub(r",\s*([\]}])", r"\1", txt)
    return json.loads(txt)


def _load_npy(path: str, allow_pickle: bool) -> np.ndarray:
    try:
        arr = np.load(path, allow_pickle=False)
    except ValueError:
        if not allow_pickle:
            raise ValueError(
                f"{path} is stored as a pickled object array. Re-run with "
                "data.allow_pickle: true (only for files from the official "
                "Rehab-Pile server)."
            )
        arr = np.load(path, allow_pickle=True)
    if arr.dtype == object:
        arr = np.array(arr.tolist())
    return arr


def list_folds(root: str, task: str, name: str) -> list[int]:
    d = os.path.join(root, task, name)
    ks = [int(m.group(1)) for x in os.listdir(d) if (m := re.fullmatch(r"fold(\d+)", x))]
    return sorted(ks)


def list_datasets(root: str, task: str) -> list[str]:
    d = os.path.join(root, task)
    if not os.path.isdir(d):
        return []
    return sorted(x for x in os.listdir(d) if os.path.isfile(os.path.join(d, x, "info.json")))


def load_fold(root: str, task: str, name: str, fold: int, allow_pickle: bool = False) -> Fold:
    base = os.path.join(root, task, name)
    info = read_info(os.path.join(base, "info.json"))
    T = int(info["length_TS"])
    J = int(info["n_joints"])
    D = int(info.get("dim", info.get("n_dim")))
    fd = os.path.join(base, f"fold{fold}")
    arrs = {
        k: _load_npy(os.path.join(fd, f"{k}_fold{fold}.npy"), allow_pickle)
        for k in ("x_train", "y_train", "x_test", "y_test")
    }
    xtr = arrs["x_train"].reshape(len(arrs["x_train"]), J, D, T).astype(np.float32)
    xte = arrs["x_test"].reshape(len(arrs["x_test"]), J, D, T).astype(np.float32)
    ytr = np.asarray(arrs["y_train"]).reshape(-1)
    yte = np.asarray(arrs["y_test"]).reshape(-1)
    classes, max_score = None, 1.0
    if task == "classification":
        classes = np.unique(np.concatenate([ytr, yte]))
        ytr = np.searchsorted(classes, ytr)
        yte = np.searchsorted(classes, yte)
    else:
        # info.json has no max_score_value in the current archive; fall back to score_range max (EHE is 0-10)
        max_score = float(info.get("max_score_value") or (info.get("score_range") or [0, 100.0])[1])
        ytr = ytr.astype(np.float32)
        yte = yte.astype(np.float32)
    return Fold(name, task, fold, xtr, ytr, xte, yte, info, classes, max_score)


def minmax_fit(x: np.ndarray) -> np.ndarray:
    """Per-dimension min/max over train set (benchmark protocol). x: (N,J,D,T)."""
    lo = x.min(axis=(0, 1, 3))
    hi = x.max(axis=(0, 1, 3))
    return np.stack([lo, hi])


def minmax_apply(x: np.ndarray, mm: np.ndarray) -> np.ndarray:
    lo, hi = mm[0][None, None, :, None], mm[1][None, None, :, None]
    return (x - lo) / np.maximum(hi - lo, 1e-8)


def leakage_check(f: Fold) -> int:
    """Count test sequences that are byte-identical to a train sequence.

    Cross-subject folds should give 0. A non-zero count means duplicated
    recordings (or a broken split) and is reported in the results.
    """
    h = lambda a: hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()
    tr = {h(a) for a in f.x_train}
    return int(sum(h(a) in tr for a in f.x_test))
