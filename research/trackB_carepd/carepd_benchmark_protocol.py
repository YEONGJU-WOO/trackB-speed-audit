"""ERP-Concept: speed-only (and clinical-features) model on CARE-PD's own benchmark protocol.

Matches the CARE-PD code (TaatiTeam/CARE-PD, test.py): predictions of all folds are pooled,
then sklearn-style classification_report; F1_0-3 = macro F1 over the labels present in
truth or prediction; F1_0-2 = macro F1 over labels [0,1,2] present in truth (score-3 walks
stay in training; a 3 predicted for them counts as an error).
Protocols: within-dataset LOSO with the official <cohort>_<N>fold_participants.pkl files;
cross-dataset (train on one cohort, test on another); LODO (train on the other three).
Units: one sample per walk of the canonical pickles, all weights 1 (no BMCLab x5).
Models (each gives one severity scalar, then ordinal cut points are chosen on the training
fold only to maximise training macro F1):
  speed     scalar = -speed
  clinical  scalar = linear L1 (median) regression on a speed spline + 6 clinical concepts,
            features standardised with training statistics only.
Usage: python -I carepd_benchmark_protocol.py <extract_out_dir> <folds_dir> <out.json>"""
import os, sys, json, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from safe_pickle import safe_load
from carepd_gam import hinge_basis
from beyond_speed import median_reg

COH = ["BMCLab", "PD-GaM", "T-SDU-PD", "3DGait"]
LOSO = {"BMCLab": "BMCLab_23fold_participants.pkl", "PD-GaM": "PD-GaM_30fold_participants.pkl",
        "T-SDU-PD": "T-SDU-PD_14fold_participants.pkl", "3DGait": "3DGait_43fold_participants.pkl"}
CLIN = ["arm_swing_min", "arm_swing_asym", "axial_rot_range", "trunk_pelvis_relph", "pci", "cadence"]
NQ = 50


def macro_f1(y, p, labels):
    f = []
    for c in labels:
        tp = np.sum((y == c) & (p == c)); fp = np.sum((y != c) & (p == c)); fn = np.sum((y == c) & (p != c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f)) if f else float("nan")


def f1_pair(y, p):
    return {"f1_0_3": macro_f1(y, p, sorted(set(y) | set(p))), "f1_0_2": macro_f1(y, p, [c for c in (0, 1, 2) if c in set(y)])}


def fit_cuts(s, y):
    """ordinal cut points on scalar s (higher = more severe), maximising training macro F1."""
    K = int(y.max()) + 1; labels = sorted(set(y.astype(int)))
    q = np.unique(np.quantile(s, np.linspace(0, 1, NQ + 1)[1:-1])); b = np.searchsorted(q, s, side="right")
    nb = len(q) + 1; cnt = np.zeros((nb, 4)); np.add.at(cnt, (b, y.astype(int)), 1)
    cum = np.vstack([np.zeros(4), cnt.cumsum(0)])                       # cum[i] = counts in bins < i
    best = (-1, None)
    for cuts in itertools.combinations(range(1, nb), K - 1):
        edges = (0,) + cuts + (nb,); conf = np.stack([cum[edges[k + 1]] - cum[edges[k]] for k in range(K)])  # (pred, true)
        f = []
        for c in labels:
            tp = conf[c, c] if c < K else 0; fp = conf[c].sum() - tp if c < K else 0; fn = conf[:, c].sum() - tp
            f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
        if np.mean(f) > best[0]: best = (np.mean(f), cuts)
    return np.array([q[c - 1] for c in best[1]])


def predict_cuts(s, cuts): return (s[:, None] > cuts[None]).sum(1)


class Model:
    def __init__(self, kind): self.kind = kind

    def scalar(self, R, fit=False):
        sp = np.array([r["speed"] for r in R], float)
        if self.kind == "speed": return -sp
        C = np.array([[r[k] for k in CLIN] for r in R], float)
        if fit:
            self.mu, self.sd = np.nanmean(C, 0), np.nanstd(C, 0) + 1e-9; _, self.knots = hinge_basis(sp[:, None])
        C = np.nan_to_num((C - self.mu) / self.sd); H, _ = hinge_basis(sp[:, None], self.knots)
        return np.column_stack([np.ones(len(sp)), H, C])

    def fit(self, R):
        y = np.array([float(r["updrs"]) for r in R]); X = self.scalar(R, fit=True)
        if self.kind != "speed":
            self.b = median_reg(X, y, np.ones(len(y)), lam=1e-2 + 0.5 * X.shape[1]); s = X @ self.b
        else: s = X
        self.cuts = fit_cuts(s, y); return self

    def predict(self, R):
        X = self.scalar(R); s = X if self.kind == "speed" else X @ self.b
        return predict_cuts(s, self.cuts)


def main(src, folds_dir, out):
    recs = [r for r in json.load(open(os.path.join(src, "records.json"))) if r.get("updrs") is not None and "error" not in r]
    by = {c: [r for r in recs if r["cohort"] == c] for c in COH}
    res = {"units": {c: len(v) for c, v in by.items()}, "loso": {}, "cross": {}, "lodo": {}}
    for kind in ("speed", "clinical"):
        res["loso"][kind] = {}
        for c in COH:
            folds = safe_load(os.path.join(folds_dir, LOSO[c])); ys, ps = [], []
            for k, f in folds.items():
                tr = [r for r in by[c] if str(r["subject"]) in set(map(str, f["train"]))]
                te = [r for r in by[c] if str(r["subject"]) in set(map(str, f["eval"]))]
                if not te: continue
                m = Model(kind).fit(tr); ys += [int(r["updrs"]) for r in te]; ps += list(m.predict(te))
            res["loso"][kind][c] = f1_pair(np.array(ys), np.array(ps))
        res["cross"][kind] = {}
        for a in COH:
            m = Model(kind).fit(by[a])
            for b in COH:
                if a == b: continue
                y = np.array([int(r["updrs"]) for r in by[b]]); res["cross"][kind][f"{a}->{b}"] = f1_pair(y, m.predict(by[b]))
        res["lodo"][kind] = {}
        for c in COH:
            m = Model(kind).fit([r for d in COH if d != c for r in by[d]])
            y = np.array([int(r["updrs"]) for r in by[c]]); res["lodo"][kind][c] = f1_pair(y, m.predict(by[c]))
        for metric in ("f1_0_3", "f1_0_2"):
            res["cross"][kind][f"mean_{metric}"] = float(np.mean([v[metric] for k, v in res["cross"][kind].items() if "->" in k]))
    json.dump(res, open(out, "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
