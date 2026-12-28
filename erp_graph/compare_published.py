"""Compare our results.jsonl with the published DeepRehabPile numbers on the
same datasets and the same folds only.

python -m erp_graph.compare_published results/pilot/results.jsonl
python -m erp_graph.compare_published results/pilot/results.jsonl --published baselines/published_rehabpile_folds.csv

Published numbers: DeepRehabPile results/*_ensemble.csv (commit f7e4d81), ensemble of
5 runs, 1500 epochs. Regression MAE/RMSE are on the original label scale
(labels / max_score_value during training, max_score_value defaults to 100 when
info.json has no such key, which is the case for KIMORE_reg and UIPRMD_reg).
"""
from __future__ import annotations

import argparse
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PUB = os.path.join(HERE, "..", "baselines", "published_rehabpile_folds.csv")
OUR_NAMES = {"fcn": "FCN(ours)", "pcg": "PCG(ours)", "fcn_pcg": "FCN+PCG(ours)",
             "erp_linear": "ERP-linear(ours)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--published", default=DEFAULT_PUB)
    ap.add_argument("--pub-models", nargs="*", default=["FCN", "LITEMV", "STGCN", "ConvTran", "MotionGRU"])
    a = ap.parse_args()
    ours = pd.DataFrame([json.loads(l) for l in open(a.jsonl) if l.strip()])
    pub = pd.read_csv(a.published)
    for task in sorted(ours.task.unique()):
        sub = ours[ours.task == task]
        key = "balanced_accuracy" if task == "classification" else "mae"
        o = pd.DataFrame({"dataset": sub.dataset, "fold": sub.fold,
                          "model": sub.model.map(lambda m: OUR_NAMES.get(m, m + "(ours)")),
                          key: sub.ensemble.map(lambda e: e[key])})
        keys = o[["dataset", "fold"]].drop_duplicates()
        p = pub[pub.model.isin(a.pub_models)].merge(keys, on=["dataset", "fold"])[["dataset", "fold", "model", key]]
        if p.empty:
            print(f"[{task}] no published rows match these datasets/folds")
            continue
        both = pd.concat([o, p])
        per_fold = both.pivot_table(index=["dataset", "fold"], columns="model", values=key)
        per_ds = per_fold.groupby(level=0).mean()
        nf = per_fold.groupby(level=0).size().rename("folds")
        print(f"\n=== {task}: {key}, mean over the folds we ran "
              f"({'higher' if task == 'classification' else 'lower'} is better) ===")
        print(pd.concat([nf, per_ds], axis=1).round(4).to_string())
        print("\nmean over datasets:", per_ds.mean().round(4).to_dict())
        if "FCN(ours)" in per_fold and "FCN" in per_fold:
            d = (per_fold["FCN(ours)"] - per_fold["FCN"]).dropna()
            print(f"FCN port check, ours minus published, per fold: mean {d.mean():+.4f}, "
                  f"median {d.median():+.4f}, n={len(d)}")


if __name__ == "__main__":
    main()
