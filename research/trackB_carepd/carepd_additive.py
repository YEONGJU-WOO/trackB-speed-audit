"""Track B main model on CARE-PD: additive concept model over named ERP coordination
edges (true left/right from SMPL), plus the clinical PD concepts as a comparison.
Each prediction splits exactly into per-concept contributions.
Folds: the official <cohort>_6fold_participants.pkl if it can be read, else a
subject-grouped 6-fold split; fold k is pooled across the four cohorts.
Usage: python -I carepd_additive.py <extract_out_dir> <folds_dir|-> <out.json>"""
import os, sys, json, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "trackB_kimore_additive"))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
import scipy_shim  # noqa: numpy stand-ins so the project's erp.py runs without scipy
import numpy as np
from erp_graph.erp import ERPConfig, build_phase_graph
from smpl_fk import KINEMATIC_TREE
from safe_pickle import safe_load
from pd_concepts import EXPECTED

CFG = ERPConfig(signal="segment", phase="erp", pos_dims=3, resample_T=128, hampel_window=3, sg_window=9)
CONCEPTS = {  # name: (bone, bone); bones are "parent>child" in SMPL joint ids
    "bilat_thigh": ("1>4", "2>5"), "bilat_shank": ("4>7", "5>8"),
    "bilat_uarm": ("16>18", "17>19"), "bilat_farm": ("18>20", "19>21"),
    "intra_leg_L": ("1>4", "4>7"), "intra_leg_R": ("2>5", "5>8"),
    "intra_arm_L": ("16>18", "18>20"), "intra_arm_R": ("17>19", "19>21"),
    "trunk_seg": ("3>6", "6>9"), "pelvis_thorax": ("0>1", "9>13"),
    "arm_trunk_L": ("16>18", "6>9"), "arm_trunk_R": ("17>19", "6>9"),
    "contra_armL_legR": ("16>18", "2>5"), "contra_armR_legL": ("17>19", "1>4"),
    "ipsi_armL_legL": ("16>18", "1>4"), "ipsi_armR_legR": ("17>19", "2>5"),
    "head_trunk": ("12>15", "6>9"),
}
CLIN = [k for k in EXPECTED] + ["cadence"]


def resample_seq(P, T):
    t0 = np.linspace(0, 1, len(P)); t1 = np.linspace(0, 1, T)
    Q = P.reshape(len(P), -1)
    return np.stack([np.interp(t1, t0, Q[:, i]) for i in range(Q.shape[1])], 1).reshape(T, *P.shape[1:])


def official_folds(folds_dir, cohort):
    """Return {subject: fold} from the official file, or None if its layout is unknown."""
    if folds_dir in (None, "-"): return None
    p = os.path.join(folds_dir, f"{cohort}_6fold_participants.pkl")
    if not os.path.exists(p): return None
    d = safe_load(p); m = {}
    items = d.items() if isinstance(d, dict) else enumerate(d)
    for k, v in items:
        test = v.get("eval", v.get("test", v.get("val"))) if isinstance(v, dict) else v
        if test is None: return None
        for s in test: m[str(s)] = int(k) if not isinstance(k, str) or k.isdigit() else len(m) % 6
    return m or None


def hashed_fold(s, k=6):
    return int(hashlib.md5(s.encode()).hexdigest(), 16) % k


def group_lasso(Z, y, groups, lam, iters=2000):
    n, p = Z.shape; L = np.linalg.norm(Z, 2) ** 2 / n; w = np.zeros(p); v = w.copy(); t = 1.0
    for _ in range(iters):
        u = v - Z.T @ (Z @ v - y) / n / L; wn = np.zeros(p)
        for gi in groups:
            nr = np.linalg.norm(u[gi]); thr = lam * np.sqrt(len(gi)) / L
            if nr > thr: wn[gi] = (1 - thr / nr) * u[gi]
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2; v = wn + (t - 1) / tn * (wn - w); w, t = wn, tn
    return w


def fit_gl(X, y, groups, subj, rng, nl=10):
    """lambda chosen by subject-grouped inner CV (MAE)."""
    mu, sd = X.mean(0), X.std(0) + 1e-8; Z = (X - mu) / sd; ym = y.mean(); yc = y - ym
    lmax = max(np.linalg.norm(Z[:, g].T @ yc) / len(y) / np.sqrt(len(g)) for g in groups)
    lams = lmax * np.logspace(-3, 0, nl); us = np.unique(subj); rng.shuffle(us)
    inner = {s: i % 4 for i, s in enumerate(us)}; fi = np.array([inner[s] for s in subj]); cv = []
    for lam in lams:
        e = 0
        for k in range(4):
            tr, te = fi != k, fi == k
            m2, s2 = X[tr].mean(0), X[tr].std(0) + 1e-8
            w = group_lasso((X[tr] - m2) / s2, y[tr] - y[tr].mean(), groups, lam, 800)
            e += np.abs(((X[te] - m2) / s2) @ w + y[tr].mean() - y[te]).sum()
        cv.append(e)
    lam = lams[int(np.argmin(cv))]; w = group_lasso(Z, yc, groups, lam)
    pred = lambda Xn: ((Xn - mu) / sd) @ w + ym
    contrib = lambda Xn: np.stack([((Xn - mu) / sd)[:, g] @ w[g] for g in groups], 1)
    return pred, contrib, w


def ridge(X, y, a=10.0):
    mu, sd = X.mean(0), X.std(0) + 1e-8; Z = (X - mu) / sd; ym = y.mean()
    w = np.linalg.solve(Z.T @ Z + a * len(y) * np.eye(Z.shape[1]) / 100, Z.T @ (y - ym))
    return lambda Xn: ((Xn - mu) / sd) @ w + ym


def macro_f1(y, p):
    p = np.clip(np.rint(p), 0, 3); fs = []
    for c in np.unique(y):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        fs.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(fs))


def main(src, folds_dir, out):
    recs = json.load(open(os.path.join(src, "records.json")))
    key = {(r["cohort"], f'{r["subject"]}/{r["walk"]}'): r for r in recs}
    X, C, y, subj, fold, coh = [], [], [], [], [], []
    for f in sorted(os.listdir(src)):
        if not f.startswith("joints_"): continue
        c = f[len("joints_"):-4]; d = np.load(os.path.join(src, f), allow_pickle=True)  # our own file
        fm = official_folds(folds_dir, c)
        for P, i in zip(d["joints"], d["ids"]):
            r = key[(c, str(i))]
            if r.get("updrs") is None or "error" in r: continue
            X.append(resample_seq(P, CFG.resample_T)); C.append([r.get(k, np.nan) for k in CLIN])
            y.append(float(r["updrs"])); s = f"{c}:{r['subject']}"; subj.append(s); coh.append(c)
            fold.append(fm.get(str(r["subject"]), hashed_fold(s)) if fm else hashed_fold(s))
    X = np.stack(X).transpose(0, 2, 3, 1)            # (N, 24, 3, T)
    C = np.nan_to_num(np.array(C, float)); y = np.array(y); subj = np.array(subj); fold = np.array(fold) % 6
    print("walks", len(y), "subjects", len(set(subj)), "score counts", np.bincount(y.astype(int)), flush=True)
    rng = np.random.default_rng(0); P = {m: np.zeros(len(y)) for m in ["mean", "allpairs_ridge", "clinical_ridge", "concept_gl", "combined_gl"]}
    contrib = np.zeros((len(y), len(CONCEPTS))); norms = []
    for k in range(6):
        tr, te = fold != k, fold == k
        if te.sum() == 0: continue
        gtr = build_phase_graph(X[tr], KINEMATIC_TREE, CFG, None)
        gte = build_phase_graph(X[te], KINEMATIC_TREE, CFG, gtr.ref)
        names = gtr.node_names; pidx = {tuple(p): i for i, p in enumerate(gtr.pairs)}
        sel = [pidx[tuple(sorted((names.index(a), names.index(b))))] for a, b in CONCEPTS.values()]
        groups = [list(range(5 * g, 5 * g + 5)) for g in range(len(sel))]
        Xa_tr, Xa_te = gtr.static.reshape(tr.sum(), -1), gte.static.reshape(te.sum(), -1)
        Xc_tr, Xc_te = gtr.static[:, sel].reshape(tr.sum(), -1), gte.static[:, sel].reshape(te.sum(), -1)
        P["mean"][te] = y[tr].mean()
        P["allpairs_ridge"][te] = ridge(Xa_tr, y[tr])(Xa_te)
        P["clinical_ridge"][te] = ridge(C[tr], y[tr])(C[te])
        pred, cfn, w = fit_gl(Xc_tr, y[tr], groups, subj[tr], rng)
        P["concept_gl"][te] = pred(Xc_te); contrib[te] = cfn(Xc_te)
        norms.append([float(np.linalg.norm(w[g])) for g in groups])
        # clinical concepts + ERP concepts in one additive model (one group per clinical concept)
        gc = groups + [[Xc_tr.shape[1] + i] for i in range(C.shape[1])]
        pred2, _, _ = fit_gl(np.c_[Xc_tr, C[tr]], y[tr], gc, subj[tr], rng)
        P["combined_gl"][te] = pred2(np.c_[Xc_te, C[te]])
        print("fold", k, {m: round(float(np.abs(np.clip(P[m][te], 0, 3) - y[te]).mean()), 3) for m in P}, flush=True)
    res = dict(n_walks=int(len(y)), n_subjects=int(len(set(subj))),
               mae={m: float(np.abs(np.clip(p, 0, 3) - y).mean()) for m, p in P.items()},
               macro_f1={m: macro_f1(y, p) for m, p in P.items()},
               mae_by_cohort={c: {m: float(np.abs(np.clip(p[np.array(coh) == c], 0, 3) - y[np.array(coh) == c]).mean())
                                  for m, p in P.items()} for c in sorted(set(coh))},
               concept_selected_folds=dict(zip(CONCEPTS, (np.array(norms) > 0).sum(0).tolist())),
               concept_mean_abs_contrib=dict(zip(CONCEPTS, np.abs(contrib).mean(0).round(4).tolist())))
    json.dump(res, open(out, "w"), indent=1); print(json.dumps({k: res[k] for k in ["mae", "macro_f1"]}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
