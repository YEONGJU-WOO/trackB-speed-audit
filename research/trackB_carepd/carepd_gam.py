"""Additive model with a nonlinear shape function per concept (sparse additive model,
SpAM / NAM style), under a pooled cross-validation protocol.

Protocol:
- subject-level GroupKFold, 5 folds, sklearn's deterministic assignment
  (largest group first into the emptiest fold), on the four CARE-PD cohorts;
- sequence-level metrics where each BMCLab walk counts 5 times: the official
  smpl2h36m preprocessing turns each 150 fps BMCLab walk into 5 phase-shifted 30 fps
  sequences. Training uses the same weights.

Shape functions: piecewise linear, f(x) = a*x + sum_k b_k*max(0, x - q_k), knots at the
training quintiles. One group per concept (all its basis columns), weighted group lasso.
Each prediction = intercept + sum of per-concept shape-function values, exactly.
Usage: python -I carepd_gam.py <extract_out_dir> <out.json>"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from carepd_additive import CFG, CONCEPTS, CLIN, resample_seq, build_phase_graph, KINEMATIC_TREE

KNOTS = (20, 40, 60, 80)


def group_kfold(groups, weights, k=5):
    """sklearn.model_selection.GroupKFold assignment (no shuffle)."""
    ug, inv = np.unique(groups, return_inverse=True)
    size = np.bincount(inv, weights=weights)
    order = np.argsort(size, kind="mergesort")[::-1]
    load = np.zeros(k); gf = np.zeros(len(ug), int)
    for g in order:
        f = int(np.argmin(load)); gf[g] = f; load[f] += size[g]
    return gf[inv]


def hinge_basis(X, knots=None):
    if knots is None:
        knots = np.percentile(X, KNOTS, axis=0).T            # (p, K)
    cols = [X] + [np.maximum(0, X - knots[:, j]) for j in range(knots.shape[1])]
    return np.concatenate(cols, 1), knots


def wgl(Z, y, w, groups, lam, iters):
    """weighted group lasso, FISTA. Z standardised, y centred."""
    W = w / w.sum(); n, p = Z.shape
    L = np.linalg.norm(Z * np.sqrt(W)[:, None], 2) ** 2
    b = np.zeros(p); v = b.copy(); t = 1.0
    for _ in range(iters):
        u = v - Z.T @ (W * (Z @ v - y)) / L; bn = np.zeros(p)
        for gi in groups:
            nr = np.linalg.norm(u[gi]); thr = lam * np.sqrt(len(gi)) / L
            if nr > thr: bn[gi] = (1 - thr / nr) * u[gi]
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2; v = bn + (t - 1) / tn * (bn - b); b, t = bn, tn
    return b


class Additive:
    """blocks: list of (name, raw feature matrix (n, d)); each block -> one group."""

    def __init__(self, nonlinear=True):
        self.nl = nonlinear

    def _design(self, blocks, fit):
        cols, groups, start = [], [], 0
        for i, (name, X) in enumerate(blocks):
            if self.nl:
                B, kn = hinge_basis(X, None if fit else self.knots[i])
                if fit: self.knots.append(kn)
            else:
                B = X
            cols.append(B); groups.append(list(range(start, start + B.shape[1]))); start += B.shape[1]
        return np.concatenate(cols, 1), groups

    def fit(self, blocks, y, w, subj, rng, nl=8):
        self.knots = []; self.names = [b[0] for b in blocks]
        X, self.groups = self._design(blocks, True)
        W = w / w.sum(); self.mu = W @ X; self.sd = np.sqrt(W @ (X - self.mu) ** 2) + 1e-8
        Z = (X - self.mu) / self.sd; self.ym = W @ y; yc = y - self.ym
        lmax = max(np.linalg.norm(Z[:, g].T @ (W * yc)) / np.sqrt(len(g)) for g in self.groups)
        lams = lmax * np.logspace(-3.5, -0.5, nl)
        us = np.unique(subj); rng.shuffle(us); fi = np.array([dict(zip(us, np.arange(len(us)) % 4))[s] for s in subj])
        cv = np.zeros(nl)
        for k in range(4):
            tr, te = fi != k, fi == k
            ytr = y[tr] - (w[tr] @ y[tr]) / w[tr].sum()
            b = np.zeros(Z.shape[1])
            for i, lam in enumerate(lams[::-1]):                 # warm path, large -> small
                b = wgl(Z[tr], ytr, w[tr], self.groups, lam, 300)
                p = Z[te] @ b + (w[tr] @ y[tr]) / w[tr].sum()
                cv[nl - 1 - i] += w[te] @ np.abs(np.clip(p, 0, 3) - y[te])
        self.lam_rel = float(lams[int(np.argmin(cv))] / lmax)
        self.b = wgl(Z, yc, w, self.groups, lams[int(np.argmin(cv))], 1500)
        return self

    def contrib(self, blocks):
        X, _ = self._design(blocks, False); Z = (X - self.mu) / self.sd
        return np.stack([Z[:, g] @ self.b[g] for g in self.groups], 1)

    def predict(self, blocks):
        return self.contrib(blocks).sum(1) + self.ym


def metrics(y, p, w):
    p = np.clip(p, 0, 3); r = np.clip(np.rint(p), 0, 3)
    def f1(classes):
        fs = []
        for c in classes:
            tp = w[(r == c) & (y == c)].sum(); fp = w[(r == c) & (y != c)].sum(); fn = w[(r != c) & (y == c)].sum()
            fs.append(2 * tp / max(2 * tp + fp + fn, 1e-9))
        return float(np.mean(fs))
    return dict(mae=float(w @ np.abs(p - y) / w.sum()), rmse=float(np.sqrt(w @ (p - y) ** 2 / w.sum())),
                f1_0_2=f1([0, 1, 2]), f1_0_3=f1([0, 1, 2, 3]))


def main(src, out):
    recs = json.load(open(os.path.join(src, "records.json")))
    key = {(r["cohort"], f'{r["subject"]}/{r["walk"]}'): r for r in recs}
    X, C, y, subj, coh = [], [], [], [], []
    for f in sorted(os.listdir(src)):
        if not f.startswith("joints_"): continue
        c = f[len("joints_"):-4]; d = np.load(os.path.join(src, f), allow_pickle=True)   # our own file
        for P, i in zip(d["joints"], d["ids"]):
            r = key[(c, str(i))]
            if r.get("updrs") is None or "error" in r: continue
            X.append(resample_seq(P, CFG.resample_T)); C.append([r.get(k, np.nan) for k in CLIN])
            y.append(float(r["updrs"])); subj.append(f"{c}:{r['subject']}"); coh.append(c)
    X = np.stack(X).transpose(0, 2, 3, 1); C = np.nan_to_num(np.array(C, float))
    y = np.array(y); subj = np.array(subj); coh = np.array(coh)
    w = np.where(coh == "BMCLab", 5.0, 1.0)
    print("weighted sequences per score", {s: int(w[y == s].sum()) for s in range(4)}, "total", int(w.sum()), flush=True)
    fold = group_kfold(subj, w, 5)
    ci = {k: i for i, k in enumerate(CLIN)}
    models = {
        "mean": None,
        "linear_clin+erp": ("lin", True, True),
        "gam_erp": ("gam", True, False),
        "gam_clin": ("gam", False, True),
        "gam_clin+erp": ("gam", True, True),
        "gam_clin+erp_no_speed": ("gam", True, "nospeed"),
        "gam_speed_only": ("gam", False, "speedonly"),
    }
    P = {m: np.zeros(len(y)) for m in models}; contribs = {}; lamrel = {m: [] for m in models}
    rng = np.random.default_rng(0)
    for k in range(5):
        tr, te = fold != k, fold == k
        gtr = build_phase_graph(X[tr], KINEMATIC_TREE, CFG, None)
        gte = build_phase_graph(X[te], KINEMATIC_TREE, CFG, gtr.ref)
        names = gtr.node_names; pidx = {tuple(p): i for i, p in enumerate(gtr.pairs)}
        sel = {c: pidx[tuple(sorted((names.index(a), names.index(b))))] for c, (a, b) in CONCEPTS.items()}
        def blocks(g, Cm, use_erp, use_clin):
            bl = [(c, g.static[:, i]) for c, i in sel.items()] if use_erp else []
            if use_clin is True: keep = CLIN
            elif use_clin == "nospeed": keep = [c for c in CLIN if c != "speed"]
            elif use_clin == "speedonly": keep = ["speed"]
            else: keep = []
            return bl + [(c, Cm[:, [ci[c]]]) for c in keep]
        for m, spec in models.items():
            if spec is None:
                P[m][te] = (w[tr] @ y[tr]) / w[tr].sum(); continue
            kind, ue, uc = spec
            btr, bte = blocks(gtr, C[tr], ue, uc), blocks(gte, C[te], ue, uc)
            mod = Additive(nonlinear=(kind == "gam")).fit(btr, y[tr], w[tr], subj[tr], rng)
            P[m][te] = mod.predict(bte); lamrel[m].append(mod.lam_rel)
            if m == "gam_clin+erp":
                cb = mod.contrib(bte); contribs.setdefault("names", mod.names)
                contribs.setdefault("abs", []).append((w[te] @ np.abs(cb)) / w[te].sum())
                contribs.setdefault("selected", []).append([float(np.linalg.norm(mod.b[g]) > 0) for g in mod.groups])
                assert np.allclose(cb.sum(1) + mod.ym, mod.predict(bte))
        print("fold", k, {m: round(metrics(y[te], P[m][te], w[te])["mae"], 3) for m in P}, flush=True)
    res = dict(protocol="subject GroupKFold-5, BMCLab weight 5",
               weighted_n=int(w.sum()), metrics={m: metrics(y, p, w) for m, p in P.items()},
               per_fold_mae={m: [metrics(y[fold == k], P[m][fold == k], w[fold == k])["mae"] for k in range(5)] for m in P},
               per_cohort_mae={c: {m: metrics(y[coh == c], P[m][coh == c], w[coh == c])["mae"] for m in P} for c in sorted(set(coh))},
               lam_rel=lamrel,
               gam_concepts=dict(zip(contribs["names"], zip(np.mean(contribs["abs"], 0).round(4).tolist(),
                                                           np.sum(contribs["selected"], 0).astype(int).tolist()))))
    np.savez(os.path.join(os.path.dirname(out) or ".", "gam_predictions.npz"), y=y, w=w, fold=fold, coh=coh, subj=subj, **P)
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res["metrics"], indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
