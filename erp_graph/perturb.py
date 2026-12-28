"""RQ3 / RQ4 helpers: training-set subsampling and test-time corruption."""
from __future__ import annotations

import numpy as np

from .data import Fold


def subsample_train(f: Fold, frac: float, seed: int = 0) -> Fold:
    """Keep a stratified fraction of training sequences (classification) or a
    random fraction (regression). Rehab-Pile files carry no subject ids, so this
    subsamples sequences, not subjects; say so in the paper."""
    if frac >= 1.0:
        return f
    rng = np.random.default_rng(seed)
    if f.task == "classification":
        idx = np.concatenate([rng.permutation(np.where(f.y_train == c)[0])[: max(1, int(round(frac * (f.y_train == c).sum())))]
                              for c in np.unique(f.y_train)])
    else:
        idx = rng.permutation(len(f.y_train))[: max(2, int(round(frac * len(f.y_train))))]
    idx.sort()
    f.x_train, f.y_train = f.x_train[idx], f.y_train[idx]
    return f


def corrupt_test(f: Fold, noise_sigma: float = 0.0, drop_frac: float = 0.0, seed: int = 0) -> Fold:
    """Gaussian joint noise (sigma as a fraction of each dimension's train range)
    and random frame dropout filled by linear interpolation, on the test split."""
    rng = np.random.default_rng(seed)
    x = f.x_test.copy()
    if noise_sigma > 0:
        rngs = f.x_train.max(axis=(0, 1, 3)) - f.x_train.min(axis=(0, 1, 3))
        x += rng.normal(size=x.shape).astype(np.float32) * (noise_sigma * rngs)[None, None, :, None]
    if drop_frac > 0:
        T = x.shape[-1]
        t = np.arange(T)
        for n in range(len(x)):
            keep = np.sort(rng.permutation(T)[: max(2, int(round((1 - drop_frac) * T)))])
            for j in range(x.shape[1]):
                for d in range(x.shape[2]):
                    x[n, j, d] = np.interp(t, keep, x[n, j, d, keep])
    f.x_test = x
    return f
