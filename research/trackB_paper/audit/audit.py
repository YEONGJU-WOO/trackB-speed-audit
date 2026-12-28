"""Model-agnostic concept audit and explainable deferral for gait-severity predictors on CARE-PD.

Input: any predictor's per-walk outputs (class probabilities p0..p3, or only an expected score),
joined to the walk-level concepts (records.json from trackB_carepd/extract_carepd.py).
All auxiliary models (speed spline, concept models) are fit out-of-fold on the official CARE-PD
6-fold participant splits, inside each cohort, so no audit number uses a walk's own label to
explain that walk.

Reports (definitions fixed in research/trackB_paper/PLAN_criteria.md before deep results):
  A1  R2_speed: share of the predictor's expected score explained by a speed spline (OOF, per cohort)
  A2  beyond-speed validity: partial Spearman of predictor vs. true score after speed adjustment
      (walk level, descriptive) and subject level (test: within-cohort subject permutation)
  A3  R2_full (speed + clinical concepts) and the concept share beyond speed
  A4  concept-speed conflict vs. predictor error (subject level, one-sided permutation)
  A5  concept-conditional error table (within-cohort terciles)
  D   deferral: AURC of 0/1 error for (i) 1 - max prob, (ii) conflict score, (iii) their rank average;
      subject bootstrap CI for (iii) - (i); risk at 80% coverage; per-walk reasons for deferred cases
Usage:
  python -I audit.py --records <records.json> --folds_dir <UPDRS fold dir> --preds a.csv [b.csv ...] --out out.json
  python -I audit.py --records ... --folds_dir ... --baselines --out out.json   (T1/T2 + self-tests)
"""
import os, sys, csv, json, argparse
import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "trackB_carepd"))
from safe_pickle import safe_load  # noqa: E402

COH = ["BMCLab", "PD-GaM", "T-SDU-PD", "3DGait"]
CLIN = ["arm_swing_min", "arm_swing_asym", "axial_rot_range", "trunk_pelvis_relph", "pci", "cadence"]
# expected direction with worse gait (+1 = larger means worse), from the B1 checkpoint; cadence has none
DIRECTION = {"speed": -1, "arm_swing_min": -1, "arm_swing_asym": +1, "axial_rot_range": -1,
             "trunk_pelvis_relph": -1, "pci": +1}
LABEL = {"speed": "walking speed", "arm_swing_min": "arm swing (smaller side)", "arm_swing_asym": "arm-swing asymmetry",
         "axial_rot_range": "trunk rotation range", "trunk_pelvis_relph": "trunk-pelvis relative phase",
         "pci": "bilateral leg coordination (PCI)"}
RNG = np.random.default_rng(2027)


# ----------------------------------------------------------------------------- data
def load_records(path):
    R = [r for r in json.load(open(path)) if r.get("updrs") is not None and "error" not in r]
    return {(r["cohort"], str(r["subject"]), str(r["walk"])): r for r in R}


def fold_of(folds_dir):
    """(cohort, subject) -> 6-fold id."""
    out = {}
    for c in COH:
        for k, f in safe_load(os.path.join(folds_dir, f"{c}_6fold_participants.pkl")).items():
            for s in f["eval"]:
                out[(c, str(s))] = int(k)
    return out


class Table:
    """Walk-level arrays for one predictor."""

    def __init__(self, rows, recs, folds):
        keep = [r for r in rows if (r["cohort"], str(r["subject"]), str(r["walk"])) in recs
                and (r["cohort"], str(r["subject"])) in folds]
        self.dropped = len(rows) - len(keep)
        rec = [recs[(r["cohort"], str(r["subject"]), str(r["walk"]))] for r in keep]
        self.cohort = np.array([r["cohort"] for r in keep]); self.subject = np.array([str(r["subject"]) for r in keep])
        self.unit = np.array([f"{c}|{s}" for c, s in zip(self.cohort, self.subject)])
        self.fold = np.array([folds[(r["cohort"], str(r["subject"]))] for r in keep])
        self.y = np.array([int(r["y"]) for r in keep])
        if all("p0" in r and r["p0"] not in ("", None) for r in keep):
            self.P = np.array([[float(r[f"p{k}"]) for k in range(4)] for r in keep])
            self.s = self.P @ np.arange(4); self.pred = self.P.argmax(1); self.conf = self.P.max(1)
        else:
            self.P = None; self.s = np.array([float(r["expected"]) for r in keep])
            self.pred = np.clip(np.round(self.s), 0, 3).astype(int); self.conf = -np.abs(self.s - np.round(self.s))
        self.speed = np.array([float(r["speed"]) for r in rec])
        self.C = np.array([[float(r.get(k, np.nan)) for k in CLIN] for r in rec])
        self.n = len(keep)


# ----------------------------------------------------------------------------- OOF auxiliary models
def hinge(x, knots):
    return np.column_stack([x] + [np.maximum(0, x - k) for k in knots])


def design(T, idx, tr, kind):
    """kind: 'speed' | 'full' (speed + clinical) | 'concepts' (clinical only, no speed). Standardised on tr."""
    sp = T.speed; knots = np.percentile(sp[tr], [25, 50, 75])
    C = T.C; mu = np.nanmean(C[tr], 0); sd = np.nanstd(C[tr], 0) + 1e-9
    Z = np.nan_to_num((C[idx] - mu) / sd)
    H = hinge(sp[idx], knots); Hm, Hs = hinge(sp[tr], knots).mean(0), hinge(sp[tr], knots).std(0) + 1e-9
    H = (H - Hm) / Hs
    if kind == "speed":
        return H
    if kind == "concepts":
        return Z
    return np.column_stack([H, Z])


def ridge_fit(X, y, lam=1.0):
    Xa = np.column_stack([np.ones(len(X)), X]); I = np.eye(Xa.shape[1]); I[0, 0] = 0
    return np.linalg.solve(Xa.T @ Xa + lam * I, Xa.T @ y)


def ridge_pred(b, X):
    return np.column_stack([np.ones(len(X)), X]) @ b


def oof(T, target, kind, lam=1.0):
    """out-of-fold prediction of `target` from design `kind`, fit within cohort on training folds."""
    out = np.full(T.n, np.nan)
    for c in COH:
        ci = np.where(T.cohort == c)[0]
        for k in np.unique(T.fold[ci]):
            te = ci[T.fold[ci] == k]; tr = ci[T.fold[ci] != k]
            if len(tr) < 10:
                continue
            b = ridge_fit(design(T, tr, tr, kind), target[tr], lam)
            out[te] = ridge_pred(b, design(T, te, tr, kind))
    return out


def r2(y, yhat):
    m = np.isfinite(yhat)
    return float(1 - np.sum((y[m] - yhat[m]) ** 2) / max(np.sum((y[m] - y[m].mean()) ** 2), 1e-12))


def boot_units(T, stat, B=1000, idx=None):
    """subject-cluster bootstrap within cohort; stat(index array) -> float."""
    idx = np.arange(T.n) if idx is None else idx
    units = {}
    for i in idx:
        units.setdefault((T.cohort[i], T.unit[i]), []).append(i)
    by_c = {}
    for (c, u), ii in units.items():
        by_c.setdefault(c, []).append(np.array(ii))
    vals = []
    for _ in range(B):
        pick = [g for c, gs in by_c.items() for g in (gs[j] for j in RNG.integers(0, len(gs), len(gs)))]
        v = stat(np.concatenate(pick))
        if np.isfinite(v):
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [np.nan, np.nan]


def zc(x, cohort):
    out = np.zeros_like(x, dtype=float)
    for c in np.unique(cohort):
        m = cohort == c; out[m] = (x[m] - np.nanmean(x[m])) / (np.nanstd(x[m]) + 1e-9)
    return out


# ----------------------------------------------------------------------------- audit pieces
def a1_a3(T):
    sh_speed = oof(T, T.s, "speed"); sh_full = oof(T, T.s, "full")
    res = {}
    for c in COH:
        i = np.where(T.cohort == c)[0]
        if len(i) < 20:
            continue
        r_sp = r2(T.s[i], sh_speed[i]); r_fu = r2(T.s[i], sh_full[i])
        ci = boot_units(T, lambda j: r2(T.s[j], sh_speed[j]), idx=i)
        res[c] = dict(n=len(i), R2_speed=r_sp, R2_speed_ci=ci, R2_full=r_fu, concept_share_beyond_speed=r_fu - r_sp,
                      unexplained=1 - r_fu)
    res["A1_cohorts_ci_low_ge_0.5"] = int(sum(v["R2_speed_ci"][0] >= 0.5 for k, v in res.items() if isinstance(v, dict)))
    res["A1_pass"] = res["A1_cohorts_ci_low_ge_0.5"] >= 3
    return res


def speed_resid(T, v):
    """in-sample residual of v on a speed spline, fitted separately in each (cohort, fold) group.
    Per fold because a cross-validated predictor is a different function in each fold: residualising on
    one spline per cohort leaves fold-level shifts that are anti-correlated with held-out labels, which
    gave a speed-only predictor (T1) a spurious partial rho of -0.36 to -0.43 in the self-test."""
    out = np.full(T.n, np.nan)
    for c in COH:
        for k in np.unique(T.fold[T.cohort == c]):
            i = np.where((T.cohort == c) & (T.fold == k))[0]
            if len(i) < 8:
                continue
            nk = int(min(9, max(1, len(i) // 15)))
            knots = np.percentile(T.speed[i], np.linspace(0, 100, nk + 2)[1:-1])
            X = np.column_stack([np.ones(len(i)), hinge(T.speed[i], knots)])
            b = np.linalg.lstsq(X, v[i], rcond=None)[0]; out[i] = v[i] - X @ b
    return out


def incremental(T, B=1000):
    """OOF: does adding z(f) to a speed-only ordinal model lower the walk-level MAE of the expected score?
    Descriptive only: a pure speed function (T1) already gains about 0.015 here from functional form."""
    e0 = np.full(T.n, np.nan); e1 = np.full(T.n, np.nan); fz = zc(T.s, T.cohort)
    for c in COH:
        ci = np.where(T.cohort == c)[0]
        for k in np.unique(T.fold[ci]):
            te = ci[T.fold[ci] == k]; tr = ci[T.fold[ci] != k]
            if len(tr) < 20:
                continue
            X0tr, X0te = design(T, tr, tr, "speed"), design(T, te, tr, "speed")
            m0 = ordinal_fit(X0tr, T.y[tr]); m1 = ordinal_fit(np.column_stack([X0tr, fz[tr]]), T.y[tr])
            e0[te] = ordinal_proba(m0, X0te) @ np.arange(4)
            e1[te] = ordinal_proba(m1, np.column_stack([X0te, fz[te]])) @ np.arange(4)
    ok = np.isfinite(e0) & np.isfinite(e1); idx = np.where(ok)[0]
    d = lambda j: float(np.mean(np.abs(e1[j] - T.y[j])) - np.mean(np.abs(e0[j] - T.y[j])))
    return dict(mae_speed=float(np.mean(np.abs(e0[ok] - T.y[ok]))), mae_speed_plus_f=float(np.mean(np.abs(e1[ok] - T.y[ok]))),
                delta=d(idx), delta_ci=boot_units(T, d, idx=idx))


def a2(T, B=1000, NPERM=2000):
    ry, rf = speed_resid(T, T.y.astype(float)), speed_resid(T, T.s); m = np.isfinite(ry) & np.isfinite(rf)
    walk_rho = float(spearmanr(zc(ry, T.cohort)[m], zc(rf, T.cohort)[m])[0])
    # subject level: unit means of residuals, z within cohort
    units = np.unique(T.unit[m]); uc = np.array([u.split("|")[0] for u in units])
    Uy = np.array([ry[m][T.unit[m] == u].mean() for u in units]); Uf = np.array([rf[m][T.unit[m] == u].mean() for u in units])
    Uy, Uf = zc(Uy, uc), zc(Uf, uc)
    rho = float(spearmanr(Uy, Uf)[0]); null = []
    for _ in range(NPERM):
        Up = Uf.copy()
        for c in np.unique(uc):
            j = np.where(uc == c)[0]; Up[j] = Uf[RNG.permutation(j)]
        null.append(spearmanr(Uy, Up)[0])
    p = float((1 + np.sum(np.abs(null) >= abs(rho))) / (1 + NPERM))
    bs = []
    for _ in range(B):
        j = np.concatenate([np.where(uc == c)[0][RNG.integers(0, np.sum(uc == c), np.sum(uc == c))] for c in np.unique(uc)])
        bs.append(spearmanr(Uy[j], Uf[j])[0])
    return dict(walk_partial_rho=walk_rho, subject_partial_rho=rho, subject_ci=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
                perm_p=p, n_subjects=int(len(units)))


def conflict_score(T):
    """|z(speed-only OOF expected score) - z(concepts-without-speed OOF expected score)|, z within cohort."""
    e_sp = oof(T, T.y.astype(float), "speed"); e_co = oof(T, T.y.astype(float), "concepts")
    return np.abs(zc(e_sp, T.cohort) - zc(e_co, T.cohort))


def a4(T, d, NPERM=2000):
    err = np.abs(T.s - T.y); units = np.unique(T.unit); uc = np.array([u.split("|")[0] for u in units])
    Ue = zc(np.array([err[T.unit == u].mean() for u in units]), uc); Ud = zc(np.array([np.nanmean(d[T.unit == u]) for u in units]), uc)
    ok = np.isfinite(Ud); Ue, Ud, uc = Ue[ok], Ud[ok], uc[ok]
    rho = float(spearmanr(Ud, Ue)[0]); null = []
    for _ in range(NPERM):
        Dp = Ud.copy()
        for c in np.unique(uc):
            j = np.where(uc == c)[0]; Dp[j] = Ud[RNG.permutation(j)]
        null.append(spearmanr(Dp, Ue)[0])
    # walk-level tercile contrast (descriptive)
    hi, lo = [], []
    for c in COH:
        i = np.where((T.cohort == c) & np.isfinite(d))[0]
        if len(i) < 9:
            continue
        q1, q2 = np.percentile(d[i], [33.3, 66.7]); hi += list(err[i][d[i] >= q2]); lo += list(err[i][d[i] <= q1])
    return dict(subject_rho=rho, perm_p_one_sided=float((1 + np.sum(np.array(null) >= rho)) / (1 + NPERM)),
                walk_mae_top_tercile=float(np.mean(hi)), walk_mae_bottom_tercile=float(np.mean(lo)))


def a5(T):
    feats = {"speed": T.speed, **{k: T.C[:, j] for j, k in enumerate(CLIN)}}; out = {}
    wrong = (T.pred != T.y).astype(float); ae = np.abs(T.s - T.y)
    for name, x in feats.items():
        rows = []
        for t in range(3):
            sel = []
            for c in COH:
                i = np.where((T.cohort == c) & np.isfinite(x))[0]
                if len(i) < 9:
                    continue
                q = np.percentile(x[i], [33.3, 66.7]); b = np.searchsorted(q, x[i])
                sel += list(i[b == t])
            sel = np.array(sel, int)
            rows.append(dict(tercile=t, n=int(len(sel)), error_rate=float(wrong[sel].mean()), mae=float(ae[sel].mean())))
        out[name] = rows
    return out


def aurc(unc, err):
    """area under risk-coverage curve; deferral removes the most uncertain first."""
    o = np.argsort(unc, kind="stable"); e = err[o]
    return float(np.mean(np.cumsum(e) / np.arange(1, len(e) + 1)))


def risk_at(unc, err, cov=0.8):
    o = np.argsort(unc, kind="stable"); k = int(round(cov * len(err))); return float(err[o][:k].mean())


def deferral(T, d, B=1000):
    err = (T.pred != T.y).astype(float); ok = np.isfinite(d); idx = np.where(ok)[0]
    u_base = 1 - T.conf if T.P is not None else -T.conf
    u_comb = (rankdata(u_base[ok]) + rankdata(d[ok])) / 2
    U = {"confidence": u_base[ok], "conflict_only": d[ok], "combined": u_comb}
    res = {k: dict(AURC=aurc(u, err[ok]), risk_at_80=risk_at(u, err[ok])) for k, u in U.items()}
    res["error_rate_all"] = float(err[ok].mean())
    pos = {g: j for j, g in enumerate(idx)}

    def delta(j):
        jj = np.array([pos[g] for g in j if g in pos])
        if len(jj) < 20:
            return np.nan
        ub = u_base[ok][jj]; uc_ = (rankdata(ub) + rankdata(d[ok][jj])) / 2
        return aurc(uc_, err[ok][jj]) - aurc(ub, err[ok][jj])

    res["delta_combined_minus_confidence"] = res["combined"]["AURC"] - res["confidence"]["AURC"]
    res["delta_ci"] = boot_units(T, delta, B=B, idx=idx)
    res["helps"] = bool(res["delta_ci"][1] < 0)
    return res, u_comb, idx


def reasons(T, i):
    """concepts that point away from the predictor's call for walk i (within-cohort z, expected direction)."""
    feats = {"speed": T.speed, **{k: T.C[:, j] for j, k in enumerate(CLIN) if k in DIRECTION}}
    m = T.cohort == T.cohort[i]; side = np.sign(T.s[i] - T.s[m].mean()) or 1.0
    out = []
    for k, x in feats.items():
        z = (x[i] - np.nanmean(x[m])) / (np.nanstd(x[m]) + 1e-9); v = DIRECTION[k] * z   # >0 points to worse
        if np.isfinite(v) and v * side < 0:
            out.append((abs(v), f"{LABEL[k]} points to {'milder' if v < 0 else 'more severe'} (z={z:+.1f})"))
    out.sort(reverse=True)
    call = "above" if side > 0 else "below"
    return f"predicted {T.pred[i]} ({call} cohort average); against it: " + ("; ".join(t for _, t in out[:2]) or "no concept disagrees")


def audit(T, name, n_reasons=8):
    d = conflict_score(T); D, u_comb, idx = deferral(T, d)
    worst = idx[np.argsort(-u_comb)[:n_reasons]]
    return dict(predictor=name, n_walks=T.n, dropped=T.dropped, A1_A3=a1_a3(T), A2=a2(T), A2_incremental_oof=incremental(T),
                A4=a4(T, d), A5=a5(T), D=D,
                example_deferrals=[dict(cohort=T.cohort[i], subject=T.subject[i], y=int(T.y[i]), reason=reasons(T, i)) for i in worst])


# ----------------------------------------------------------------------------- transparent baselines
def ordinal_fit(X, y, lam=1.0):
    """proportional-odds logistic with L2; returns (beta, cuts) for classes 0..K-1 present."""
    K = int(y.max()) + 1; p = X.shape[1]

    def unpack(th):
        b = th[:p]; c = np.cumsum(np.r_[th[p], np.exp(th[p + 1:])]); return b, c

    def nll(th):
        b, c = unpack(th); eta = X @ b
        F = 1 / (1 + np.exp(-(c[None] - eta[:, None])))             # P(y <= k)
        F = np.column_stack([np.zeros(len(y)), F, np.ones(len(y))])
        pr = np.clip(F[np.arange(len(y)), y + 1] - F[np.arange(len(y)), y], 1e-12, 1)
        return -np.log(pr).sum() + lam * b @ b

    th0 = np.r_[np.zeros(p), -1.0, np.zeros(K - 2)]
    th = minimize(nll, th0, method="L-BFGS-B").x
    return unpack(th)


def ordinal_proba(model, X):
    b, c = model; eta = X @ b; F = 1 / (1 + np.exp(-(c[None] - eta[:, None])))
    F = np.column_stack([np.zeros(len(X)), F, np.ones(len(X))]); P = np.diff(F, axis=1)
    return np.column_stack([P, np.zeros((len(X), 4 - P.shape[1]))])


def baseline_rows(recs, folds, kind):
    """T1 (speed) / T2 (speed + concepts): within-cohort 6-fold OOF probabilities, same rows as a predictor CSV."""
    keys = [k for k in recs if (k[0], k[1]) in folds]
    rows = [dict(cohort=k[0], subject=k[1], walk=k[2], y=int(recs[k]["updrs"])) for k in keys]
    T = Table([dict(r, expected=0) for r in rows], recs, folds); P = np.zeros((T.n, 4))
    for c in COH:
        ci = np.where(T.cohort == c)[0]
        for k in np.unique(T.fold[ci]):
            te = ci[T.fold[ci] == k]; tr = ci[T.fold[ci] != k]
            m = ordinal_fit(design(T, tr, tr, kind), T.y[tr], lam=1.0)
            P[te] = ordinal_proba(m, design(T, te, tr, kind))
    return [dict(r, p0=P[i, 0], p1=P[i, 1], p2=P[i, 2], p3=P[i, 3]) for i, r in enumerate(rows)]


def macro_f1(y, p):
    f = []
    for c in sorted(set(y) | set(p)):
        tp = np.sum((y == c) & (p == c)); fp = np.sum((y != c) & (p == c)); fn = np.sum((y == c) & (p != c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.zeros(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1, run)
    return adj.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True); ap.add_argument("--folds_dir", required=True)
    ap.add_argument("--preds", nargs="*", default=[]); ap.add_argument("--protocol", default="6fold")
    ap.add_argument("--baselines", action="store_true"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    recs = load_records(a.records); folds = fold_of(a.folds_dir); res = {"predictors": {}}
    preds = {}
    if a.baselines:
        preds["T1_speed"] = baseline_rows(recs, folds, "speed")
        preds["T2_speed_concepts"] = baseline_rows(recs, folds, "full")
        # self-tests with known answers
        T1 = preds["T1_speed"]; ys = np.array([r["y"] for r in T1], float)
        preds["selftest_noisy_oracle"] = [dict(r, p0="", expected=float(y + RNG.normal(0, 0.6))) for r, y in zip(T1, ys)]
    for f in a.preds:
        rows = list(csv.DictReader(open(f)))
        for m in sorted(set(r.get("model", os.path.basename(f)) for r in rows)):
            preds[m] = [r for r in rows if r.get("model", os.path.basename(f)) == m and r.get("protocol", a.protocol) == a.protocol]
    for name, rows in preds.items():
        T = Table(rows, recs, folds)
        out = audit(T, name)
        out["f1_0_3_by_cohort"] = {c: macro_f1(T.y[T.cohort == c], T.pred[T.cohort == c]) for c in COH if np.any(T.cohort == c)}
        res["predictors"][name] = out
        print(name, json.dumps({k: out[k] for k in ("f1_0_3_by_cohort",)}), "| A1",
              {c: round(v["R2_speed"], 2) for c, v in out["A1_A3"].items() if isinstance(v, dict)},
              "| A2 rho", round(out["A2"]["subject_partial_rho"], 3), "p", round(out["A2"]["perm_p"], 4),
              "| incr dMAE", round(out["A2_incremental_oof"]["delta"], 3), out["A2_incremental_oof"]["delta_ci"],
              "| D delta", round(out["D"]["delta_combined_minus_confidence"], 4), out["D"]["delta_ci"], flush=True)
    names = [n for n in res["predictors"] if not n.startswith("selftest")]
    adj = holm([res["predictors"][n]["A2"]["perm_p"] for n in names])
    res["A2_holm"] = dict(zip(names, adj))
    json.dump(res, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
