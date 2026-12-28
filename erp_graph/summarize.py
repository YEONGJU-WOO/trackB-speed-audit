"""Aggregate results.jsonl: mean over folds per dataset, then per-model
averages, average rank, win/tie/loss and two-sided Wilcoxon signed-rank tests
against a reference model (the Rehab-Pile MCM style comparison).

python -m erp_graph.summarize results/results.jsonl --ref fcn
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--ref", default="fcn")
    ap.add_argument("--csv", help="write per-dataset table here")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.jsonl) if l.strip()]
    for task in sorted({r["task"] for r in rows}):
        sub = [r for r in rows if r["task"] == task]
        key = "balanced_accuracy" if task == "classification" else "mae"
        higher = task == "classification"
        d = defaultdict(list)
        for r in sub:
            d[(r["dataset"], r["model"])].append(r["ensemble"][key])
        df = pd.Series({k: np.mean(v) for k, v in d.items()}).unstack()
        print(f"\n=== {task}: {key} (mean over folds; {'higher' if higher else 'lower'} is better) ===")
        print(df.round(4).to_string())
        if a.csv:
            df.to_csv(a.csv.replace(".csv", f"_{task}.csv"))
        df = df.dropna()
        if len(df) == 0:
            continue
        ranks = (-df if higher else df).rank(axis=1).mean()
        print("\nmean:", df.mean().round(4).to_dict())
        print("average rank:", ranks.round(2).to_dict())
        if a.ref in df.columns:
            for m in df.columns:
                if m == a.ref:
                    continue
                diff = df[m] - df[a.ref]
                if not higher:
                    diff = -diff
                w, t, l = int((diff > 1e-9).sum()), int((diff.abs() <= 1e-9).sum()), int((diff < -1e-9).sum())
                p = wilcoxon(df[m], df[a.ref]).pvalue if len(df) >= 5 and (diff != 0).any() else float("nan")
                print(f"{m} vs {a.ref}: win/tie/loss = {w}/{t}/{l}, Wilcoxon p = {p:.4g}"
                      + ("" if len(df) >= 5 else "  (need >= 5 datasets for a test)"))


if __name__ == "__main__":
    main()
