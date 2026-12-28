"""Training and evaluation on one dataset fold (Rehab-Pile protocol:
fixed epochs, ReduceLROnPlateau on training loss, keep the weights with the
lowest training loss, ensemble the runs by averaging predictions)."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import Fold, minmax_apply, minmax_fit
from .erp import ERPConfig, build_phase_graph, resample
from .models import build_model


def prepare(fold: Fold, ecfg: ERPConfig):
    mm = minmax_fit(fold.x_train)
    out, ref = {}, None
    for split, x in (("train", fold.x_train), ("test", fold.x_test)):
        raw = resample(minmax_apply(x, mm), ecfg.resample_T)
        N, J, D, T = raw.shape
        g = build_phase_graph(x, fold.kinematic_tree, ecfg, ref)
        ref = g.ref
        out[split] = {"raw": raw.reshape(N, J * D, T), "node": g.node, "edge": g.edge,
                      "static": g.static.reshape(N, -1)}
        out["pairs"], out["node_names"] = g.pairs, g.node_names
    return out


def _batches(d, idx, bs):
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        yield {k: torch.from_numpy(d[k][j]) for k in ("raw", "node", "edge")}


def metrics(task, y, pred, max_score=1.0):
    if task == "classification":
        return {"accuracy": float(accuracy_score(y, pred)),
                "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
                "f1_macro": float(f1_score(y, pred, average="macro"))}
    # y is in the original score scale; models predict y / max_score
    e = np.asarray(pred, dtype=float) * max_score - np.asarray(y, dtype=float)
    return {"mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean()))}


def run_handcrafted(fold: Fold, feats):
    """ERP-all-pairs summary (mean relative phase as cos/sin, phase-locking
    value, mean/std relative phase distance per pair) + linear model."""
    Xtr, Xte = feats["train"]["static"], feats["test"]["static"]
    if fold.task == "classification":
        cv = max(2, min(5, int(np.bincount(fold.y_train).min())))
        m = make_pipeline(StandardScaler(), LogisticRegressionCV(cv=cv, max_iter=2000, scoring="accuracy"))
        m.fit(Xtr, fold.y_train)
        return m.predict(Xte), m.predict_proba(Xte)
    m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
    m.fit(Xtr, fold.y_train / fold.max_score)
    p = m.predict(Xte)
    return p, p


def _shuffle_edges(d, seed):
    """Diagnostic control: permute the per-sample ERP edge tensors across samples
    (within one split), so edges keep their marginal distribution but no longer
    belong to the sample's own node signals or label."""
    rng = np.random.default_rng(seed)
    return {**d, "edge": d["edge"][rng.permutation(len(d["edge"]))]}


def run_deep(model_name, fold: Fold, feats, tcfg: dict, mcfg: dict, seed: int, device="cpu"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr, te = feats["train"], feats["test"]
    if model_name.endswith("_shuf"):          # pcg_shuf: same model, edges shuffled across samples
        model_name = model_name[:-len("_shuf")]
        tr, te = _shuffle_edges(tr, seed + 7), _shuffle_edges(te, seed + 11)
    clf = fold.task == "classification"
    n_out = len(fold.classes) if clf else 1
    model = build_model(model_name, n_out, tr["raw"].shape[1], tr["node"].shape[1],
                        feats["pairs"], mcfg).to(device)
    wd = mcfg.get("pcg_reg_wd", 1e-3) if model_name == "pcg_reg" else 0.0
    opt = torch.optim.Adam(model.parameters(), lr=tcfg.get("lr", 1e-3), weight_decay=wd)
    log_every = tcfg.get("curve_every", 0)
    curve = []

    def _eval_mae(d, yy):              # diagnostic curve only; never used for model selection
        model.eval()
        with torch.no_grad():
            o = torch.cat([model({k: v.to(device) for k, v in b.items()})[0].squeeze(-1)
                           for b in _batches(d, np.arange(len(yy)), 256)]).cpu().numpy()
        model.train()
        return float(np.abs(o * fold.max_score - yy).mean())
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, factor=0.5, patience=tcfg.get("lr_patience", 50), min_lr=1e-4)
    loss_fn = nn.CrossEntropyLoss() if clf else nn.MSELoss()
    y = torch.from_numpy(fold.y_train.astype(np.int64 if clf else np.float32) if clf
                         else (fold.y_train / fold.max_score).astype(np.float32))
    n, bs = len(y), tcfg.get("batch_size", 64)
    best, best_state = float("inf"), None
    t0 = time.time()
    for ep in range(tcfg.get("epochs", 1500)):
        model.train()
        perm = np.random.permutation(n)
        tot = 0.0
        for idx_start in range(0, n, bs):
            idx = perm[idx_start:idx_start + bs]
            if len(idx) < 2:            # BatchNorm needs >1 sample
                continue
            b = {k: torch.from_numpy(tr[k][idx]).to(device) for k in ("raw", "node", "edge")}
            out, _ = model(b)
            out = out if clf else out.squeeze(-1)
            loss = loss_fn(out, y[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        tot /= n
        sched.step(tot)
        if log_every and not clf and (ep + 1) % log_every == 0:
            curve.append([ep + 1, tot, _eval_mae(tr, fold.y_train.astype(float)),
                          _eval_mae(te, np.asarray(fold.y_test, dtype=float))])
        if tot < best:
            best, best_state = tot, copy.deepcopy(model.state_dict())
    train_time = time.time() - t0
    model.load_state_dict(best_state)
    model.eval()
    outs, gates = [], []
    with torch.no_grad():
        for b in _batches(te, np.arange(len(fold.y_test)), 256):
            o, ex = model({k: v.to(device) for k, v in b.items()})
            outs.append(torch.softmax(o, -1) if clf else o.squeeze(-1))
            if "edge_gate" in ex:
                gates.append(ex["edge_gate"].cpu())
    out = torch.cat(outs).cpu().numpy()
    gate = torch.cat(gates).numpy() if gates else None
    return out, gate, {"train_time_s": train_time, "best_train_loss": best,
                       "n_params": sum(p.numel() for p in model.parameters()),
                             **({"curve": curve} if curve else {})}
