"""Run experiments: python -m erp_graph.run --config configs/pilot.yaml"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import time

import numpy as np
import torch
import yaml

from .data import leakage_check, list_datasets, list_folds, load_fold
from .erp import ERPConfig
from .perturb import corrupt_test, subsample_train
from .train import metrics, prepare, run_deep, run_handcrafted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--datasets", nargs="*", help="override config datasets ('all' = every dataset found)")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--folds", nargs="*", type=int)
    ap.add_argument("--task", choices=["classification", "regression"])
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--runs", type=int)
    ap.add_argument("--out", help="results directory")
    ap.add_argument("--seed-offset", type=int, default=0, help="added to every training seed (extra seeds)")
    ap.add_argument("--train-fraction", type=float, help="RQ3: fraction of training sequences kept")
    ap.add_argument("--noise-sigma", type=float, help="RQ4: test noise, fraction of coordinate range")
    ap.add_argument("--drop-frac", type=float, help="RQ4: fraction of test frames dropped")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    task = a.task or cfg["task"]
    root = cfg["data"]["root"]
    tcfg = dict(cfg["train"])
    if a.epochs:
        tcfg["epochs"] = a.epochs
    runs = a.runs or tcfg.get("runs", 5)
    models = a.models or cfg["models"]
    ds = a.datasets or cfg["datasets"]
    found = list_datasets(root, task)
    sel = []
    for pat in ds:
        pat = "*" if pat == "all" else pat
        sel += fnmatch.filter(found, pat) if any(c in pat for c in "*?[") else [pat]
    ds = sel
    if not ds:
        raise SystemExit(f"no datasets matched under {root}/{task}; found: {found[:10]}")
    out_dir = a.out or cfg.get("out", "results")
    os.makedirs(out_dir, exist_ok=True)
    torch.set_num_threads(cfg.get("threads", os.cpu_count()))
    device = "cuda" if torch.cuda.is_available() and cfg.get("device", "auto") != "cpu" else "cpu"
    ecfg = ERPConfig(**cfg.get("erp", {}))
    log = open(os.path.join(out_dir, "results.jsonl"), "a")
    print(f"device={device} datasets={ds} models={models} runs={runs} epochs={tcfg.get('epochs')}")
    for name in ds:
        folds = a.folds if a.folds is not None else cfg.get("folds") or list_folds(root, task, name)
        for k in folds:
            fold = load_fold(root, task, name, k, cfg["data"].get("allow_pickle", False))
            leak = leakage_check(fold)
            frac = a.train_fraction or tcfg.get("train_fraction", 1.0)
            pert = dict(cfg.get("perturb") or {})
            if a.noise_sigma is not None:
                pert["noise_sigma"] = a.noise_sigma
            if a.drop_frac is not None:
                pert["drop_frac"] = a.drop_frac
            fold = subsample_train(fold, frac, seed=k)
            if pert:
                fold = corrupt_test(fold, seed=k, **pert)
            feats = prepare(fold, ecfg)
            print(f"[{name} fold{k}] train={len(fold.y_train)} test={len(fold.y_test)} "
                  f"nodes={feats['train']['node'].shape[1]} pairs={len(feats['pairs'])} "
                  f"duplicate_test_in_train={leak}")
            for m in models:
                t0 = time.time()
                if m == "erp_linear":
                    pred, _ = run_handcrafted(fold, feats)
                    info, per_run = {}, []
                else:
                    agg, per_run, info = None, [], {}
                    for r in range(runs):
                        out, gate, info = run_deep(m, fold, feats, tcfg, cfg, seed=1000 * k + r + 100 * a.seed_offset,
                                                   device=device)
                        p = out.argmax(1) if task == "classification" else out
                        per_run.append(metrics(task, fold.y_test, p, fold.max_score))
                        agg = out if agg is None else agg + out
                        if gate is not None and r == 0:
                            gdir = os.path.join(out_dir, "edge_gates", name)
                            os.makedirs(gdir, exist_ok=True)
                            np.savez_compressed(os.path.join(gdir, f"fold{k}_{m}.npz"), gate=gate,
                                                pairs=feats["pairs"], names=np.array(feats["node_names"]),
                                                y=fold.y_test)
                    agg /= runs
                    pred = agg.argmax(1) if task == "classification" else agg
                res = metrics(task, fold.y_test, pred, fold.max_score)
                rec = {"task": task, "dataset": name, "fold": k, "model": m, "ensemble": res,
                       "runs": per_run, "duplicate_test_in_train": leak,
                       "phase": ecfg.phase, "signal": ecfg.signal, "epochs": tcfg.get("epochs"),
                       "train_fraction": frac, "seed_offset": a.seed_offset, "perturb": pert,
                       "seconds": round(time.time() - t0, 1), **info,
                       # per-sequence test predictions (original label / score scale) for pooled metrics
                       "y_true": np.asarray(fold.y_test).tolist(),
                       "y_pred": (np.asarray(pred) if task == "classification"
                                  else np.asarray(pred, dtype=float) * fold.max_score).tolist()}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(f"   {m:15s} {json.dumps(res)}  ({rec['seconds']}s)")


if __name__ == "__main__":
    main()
