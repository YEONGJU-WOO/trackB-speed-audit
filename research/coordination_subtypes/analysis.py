"""Coordination subtype analysis on CARE-PD, as fixed in PLAN.md (numpy only).
Usage: OMP_NUM_THREADS=1 python3 -I analysis.py out/units.npz out/result.json"""
import os, sys, json, time
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import coord_features as cf

KMAX = 6; NINIT = 10; NNULL = 100; NBOOT = 200; NPERM = 20000
UPDRS_COH = ["3DGait", "BMCLab", "PD-GaM", "T-SDU-PD"]


# ---------------- clustering primitives ----------------
def kmeanspp(X, k, rng):
    C = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        d = np.min(((X[:, None] - np.array(C)[None]) ** 2).sum(-1), 1); C.append(X[rng.choice(len(X), p=d / d.sum())])
    return np.array(C)


def kmeans(X, k, rng, n_init=NINIT, it=100):
    best = (np.inf, None)
    for _ in range(n_init):
        C = kmeanspp(X, k, rng)
        for _ in range(it):
            lab = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), 1)
            Cn = np.array([X[lab == j].mean(0) if np.any(lab == j) else C[j] for j in range(k)])
            if np.allclose(Cn, C): break
            C = Cn
        w = ((X - C[lab]) ** 2).sum()
        if w < best[0]: best = (w, lab)
    return best[1], best[0]


def _logpdf(X, mu, cov):
    d = X.shape[1]; L = np.linalg.cholesky(cov); z = np.linalg.solve(L, (X - mu).T)
    return -0.5 * (z ** 2).sum(0) - np.log(np.diag(L)).sum() - 0.5 * d * np.log(2 * np.pi)


def gmm_fit(X, k, rng, n_init=NINIT, it=300, reg=1e-3):
    n, d = X.shape; best = None
    for _ in range(n_init):
        lab = np.argmin(((X[:, None] - kmeanspp(X, k, rng)[None]) ** 2).sum(-1), 1); R = np.eye(k)[lab]; ll_old = -np.inf
        for _ in range(it):
            Nk = R.sum(0) + 1e-10; w = Nk / n; mu = (R.T @ X) / Nk[:, None]
            cov = np.array([((R[:, j, None] * (X - mu[j])).T @ (X - mu[j])) / Nk[j] + reg * np.eye(d) for j in range(k)])
            lp = np.column_stack([np.log(w[j]) + _logpdf(X, mu[j], cov[j]) for j in range(k)])
            m = lp.max(1, keepdims=True); lse = m[:, 0] + np.log(np.exp(lp - m).sum(1)); ll = lse.sum(); R = np.exp(lp - lse[:, None])
            if ll - ll_old < 1e-6 * abs(ll): break
            ll_old = ll
        if best is None or ll > best["ll"]: best = {"w": w, "mu": mu, "cov": cov, "ll": float(ll)}
    p = k * d + k * d * (d + 1) / 2 + k - 1; best["bic"] = float(-2 * best["ll"] + p * np.log(n)); best["k"] = k
    return best


def gmm_predict(g, X):
    lp = np.column_stack([np.log(g["w"][j]) + _logpdf(X, g["mu"][j], g["cov"][j]) for j in range(g["k"])]); return np.argmax(lp, 1)


def bic_path(X, rng):
    G = [gmm_fit(X, k, rng) for k in range(1, KMAX + 1)]; b = np.array([g["bic"] for g in G])
    return G, b


def silhouette(X, lab):
    if len(np.unique(lab)) < 2: return np.nan
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)); s = []
    for i in range(len(X)):
        own = lab == lab[i]; a = D[i, own].sum() / max(own.sum() - 1, 1)
        b = min(D[i, lab == c].mean() for c in np.unique(lab) if c != lab[i]); s.append((b - a) / max(a, b) if own.sum() > 1 else 0)
    return float(np.mean(s))


def gap_stat(X, rng, B=20):
    lo, hi = X.min(0), X.max(0); Wk, Wb = [], []
    for k in range(1, KMAX + 1):
        Wk.append(np.log(kmeans(X, k, rng, 5)[1] if k > 1 else ((X - X.mean(0)) ** 2).sum()))
        ref = []
        for _ in range(B):
            U = rng.uniform(lo, hi, X.shape); ref.append(np.log(kmeans(U, k, rng, 3)[1] if k > 1 else ((U - U.mean(0)) ** 2).sum()))
        Wb.append((np.mean(ref), np.std(ref) * np.sqrt(1 + 1 / B)))
    gap = [Wb[i][0] - Wk[i] for i in range(KMAX)]
    for k in range(KMAX - 1):
        if gap[k] >= gap[k + 1] - Wb[k + 1][1]: return k + 1, [round(g, 3) for g in gap]
    return KMAX, [round(g, 3) for g in gap]


def pca(Z, frac=0.8, cap=8):
    mu = Z.mean(0); U, s, Vt = np.linalg.svd(Z - mu, full_matrices=False); ev = s ** 2 / (s ** 2).sum()
    m = min(cap, int(np.searchsorted(np.cumsum(ev), frac) + 1)); return mu, Vt[:m], ev


def copula_sample(Z, rng):
    n, d = Z.shape; R = np.argsort(np.argsort(Z, 0), 0); q = (R + 0.5) / n
    ns = np.sqrt(2) * erfinv(2 * q - 1); C = np.corrcoef(ns.T)
    G = rng.multivariate_normal(np.zeros(d), C, n); sv = np.sort(Z, 0); r = np.argsort(np.argsort(G, 0), 0)
    return np.take_along_axis(sv, r, 0)


def erfinv(y):
    a = 0.147; ln = np.log(1 - y ** 2); t = 2 / (np.pi * a) + ln / 2
    x = np.sign(y) * np.sqrt(np.sqrt(t ** 2 - ln / a) - t)
    for _ in range(2): x -= (erf(x) - y) / (2 / np.sqrt(np.pi) * np.exp(-x ** 2))
    return x


def erf(x):
    t = 1 / (1 + 0.3275911 * np.abs(x)); y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-x ** 2)
    return np.sign(x) * y


def mi(a, b):
    ua, ia = np.unique(a, return_inverse=True); ub, ib = np.unique(b, return_inverse=True); T = np.zeros((len(ua), len(ub)))
    np.add.at(T, (ia, ib), 1); P = T / T.sum(); pa, pb = P.sum(1), P.sum(0); nz = P > 0
    return float((P[nz] * np.log(P[nz] / np.outer(pa, pb)[nz])).sum()), float(-(pa * np.log(pa)).sum()), float(-(pb * np.log(pb)).sum())


def ami(a, b, rng, n=200):
    m, ha, hb = mi(a, b); e = np.mean([mi(a, rng.permutation(b))[0] for _ in range(n)]); den = (ha + hb) / 2 - e
    return float((m - e) / den) if den > 1e-12 else 0.0


# ---------------- parallel jobs ----------------
def _null_job(args):
    Zf, m, seed = args; rng = np.random.default_rng(seed); Zs = copula_sample(Zf, rng)
    Zs = (Zs - Zs.mean(0)) / Zs.std(0); mu, V, _ = pca(Zs); X = (Zs - mu) @ V[:m].T if V.shape[0] >= m else (Zs - mu) @ V.T
    b = [gmm_fit(X, k, rng)["bic"] for k in range(1, KMAX + 1)]; return float(b[0] - min(b))


def _boot_job(args):
    X, k, idx, seed = args; rng = np.random.default_rng(seed); g = gmm_fit(X[idx], k, rng); return gmm_predict(g, X)


def _ps_job(args):
    X, k, tr, te, seed = args; rng = np.random.default_rng(seed)
    gt = gmm_fit(X[tr], k, rng); a = gmm_predict(gt, X[te]); gs = gmm_fit(X[te], k, rng); b = gmm_predict(gs, X[te]); ps = []
    for c in np.unique(b):
        idx = np.where(b == c)[0]
        if len(idx) < 2: continue
        same = [a[i] == a[j] for ii, i in enumerate(idx) for j in idx[ii + 1:]]; ps.append(np.mean(same))
    return float(min(ps)) if ps else np.nan


# ---------------- helpers ----------------
def hinge(x, kn): return np.column_stack([x] + [np.maximum(x - k, 0) for k in kn])


def adjust(F, sp, cad, coh, mode):
    if mode == "V0": R = F.copy()
    elif mode == "V1":
        X = np.column_stack([np.ones(len(sp)), hinge(sp, np.percentile(sp, [20, 40, 60, 80])), hinge(cad, np.percentile(cad, [25, 50, 75]))])
        R = F - X @ np.linalg.lstsq(X, F, rcond=None)[0]
    else:
        R = np.zeros_like(F)
        for c in np.unique(coh):
            m = coh == c; X = np.column_stack([np.ones(m.sum()), sp[m], cad[m]]); r = F[m] - X @ np.linalg.lstsq(X, F[m], rcond=None)[0]
            R[m] = r / r.std(0)
    return (R - R.mean(0)) / R.std(0)


def rank(v): return np.argsort(np.argsort(v, kind="mergesort")).astype(float)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); out = np.empty_like(p); run = 0
    for i, j in enumerate(o): run = max(run, (len(p) - i) * p[j]); out[j] = min(1.0, run)
    return out.tolist()


def wkappa(a, b, K=5):
    O = np.zeros((K, K)); np.add.at(O, (a - 1, b - 1), 1); O /= O.sum(); E = np.outer(O.sum(1), O.sum(0))
    Wt = np.abs(np.subtract.outer(np.arange(K), np.arange(K))) / (K - 1); den = (Wt * E).sum()
    return float(1 - (Wt * O).sum() / den) if den > 0 else np.nan


# ---------------- clinical tests (C1-C4) ----------------
def clinical(score, M, rng, categorical):
    """score: per-unit cluster label (categorical) or continuous value. Returns dict with stats and p."""
    coh, grp, med, person = M["coh"], M["grp"], M["med"], M["person"]; out = {}
    # C1 UPDRS within cohort
    m = np.isin(coh, UPDRS_COH) & np.isfinite(M["updrs"])
    def c1(s):
        tot = 0.0
        for c in UPDRS_COH:
            k = m & (coh == c)
            if k.sum() < 3: continue
            ry = rank(M["updrs"][k])
            if categorical: tot += sum((ry[s[k] == g].mean() - ry.mean()) ** 2 * (s[k] == g).sum() for g in np.unique(s[k])) / k.sum() ** 2
            else: tot += np.corrcoef(rank(s[k]), ry)[0, 1] * k.sum()
        return tot
    obs = c1(score); perm = []; idx = {c: np.where(m & (coh == c))[0] for c in UPDRS_COH}
    for _ in range(NPERM):
        s = score.copy()
        for c, ii in idx.items(): s[ii] = score[rng.permutation(ii)]
        perm.append(c1(s))
    perm = np.array(perm); p1 = float((1 + np.sum((np.abs(perm) if not categorical else perm) >= (abs(obs) if not categorical else obs) - 1e-12)) / (NPERM + 1))
    if categorical:
        tab = {str(g): {"n": int(((score == g) & m).sum()), "updrs_mean": round(float(np.mean(M["updrs"][(score == g) & m])), 3) if ((score == g) & m).any() else None} for g in np.unique(score)}
        out["C1_updrs"] = {"table": tab, "p": p1}
    else:
        out["C1_updrs"] = {"pooled_within_cohort_rho": round(float(obs / m.sum()), 3), "p": p1}
    # C2 DNE diagnosis
    d = coh == "DNE"; g = grp[d]; s = score[d]
    def c2(gg):
        if categorical:
            T = np.array([[np.sum((gg == a) & (s == b)) for b in np.unique(s)] for a in np.unique(g)], float); E = np.outer(T.sum(1), T.sum(0)) / T.sum()
            return float(((T - E) ** 2 / np.maximum(E, 1e-9)).sum())
        r = rank(s); return float(sum((r[gg == a].mean() - r.mean()) ** 2 * (gg == a).sum() for a in np.unique(gg)))
    obs = c2(g); perm = np.array([c2(rng.permutation(g)) for _ in range(NPERM)]); p2 = float((1 + np.sum(perm >= obs - 1e-12)) / (NPERM + 1))
    if categorical:
        out["C2_dne_dx"] = {"table": {a: {str(b): int(np.sum((g == a) & (s == b))) for b in np.unique(s)} for a in np.unique(g)}, "p": p2}
    else:
        out["C2_dne_dx"] = {"mean_by_group": {a: round(float(s[g == a].mean()), 3) for a in np.unique(g)}, "p": p2}
    # C3 BMCLab ON vs OFF, same person
    b = coh == "BMCLab"; both = [q for q in np.unique(person[b]) if {"on", "off"} <= set(med[b & (person == q)])]
    off = np.array([score[b & (person == q) & (med == "off")][0] for q in both]); on = np.array([score[b & (person == q) & (med == "on")][0] for q in both])
    if categorical:
        cats = np.unique(score)
        def c3(o, n): return float(sum((np.sum(o == c) - np.sum(n == c)) ** 2 for c in cats))
        obs = c3(off, on); perm = []
        for _ in range(NPERM):
            f = rng.random(len(both)) < 0.5; o2 = np.where(f, on, off); n2 = np.where(f, off, on); perm.append(c3(o2, n2))
        p3 = float((1 + np.sum(np.array(perm) >= obs - 1e-12)) / (NPERM + 1))
        out["C3_med"] = {"n_people": len(both), "switched": int(np.sum(off != on)), "off_counts": {str(c): int(np.sum(off == c)) for c in cats},
                         "on_counts": {str(c): int(np.sum(on == c)) for c in cats}, "p": p3}
    else:
        dd = off - on; obs = dd.mean(); perm = (rng.choice([-1, 1], (NPERM, len(dd))) * dd).mean(1)
        out["C3_med"] = {"n_people": len(both), "off_minus_on": round(float(obs), 3), "p": float((1 + np.sum(np.abs(perm) >= abs(obs) - 1e-12)) / (NPERM + 1))}
    # C4 BMCLab freezers vs non (units; persons permuted)
    ppl = np.unique(person[b]); fz = {q: grp[b & (person == q)][0] == "freezers" for q in ppl}; ub = np.where(b)[0]
    def c4(lab):
        f = np.array([lab[person[i]] for i in ub]); s = score[ub]
        if categorical:
            T = np.array([[np.sum((f == a) & (s == c)) for c in np.unique(s)] for a in (True, False)], float); E = np.outer(T.sum(1), T.sum(0)) / T.sum()
            return float(((T - E) ** 2 / np.maximum(E, 1e-9)).sum())
        return float(abs(s[f].mean() - s[~f].mean()))
    obs = c4(fz); perm = []
    vals = list(fz.values())
    for _ in range(NPERM):
        pv = rng.permutation(vals); perm.append(c4(dict(zip(ppl, pv))))
    p4 = float((1 + np.sum(np.array(perm) >= obs - 1e-12)) / (NPERM + 1))
    f = np.array([fz[person[i]] for i in ub])
    out["C4_freezing"] = ({"table": {nm: {str(c): int(np.sum((f == v) & (score[ub] == c))) for c in np.unique(score[ub])} for nm, v in (("freezers", True), ("non", False))}, "p": p4}
                          if categorical else {"freezer_minus_non": round(float(score[ub][f].mean() - score[ub][~f].mean()), 3), "p": p4})
    ps = [out[k]["p"] for k in ("C1_updrs", "C2_dne_dx", "C3_med", "C4_freezing")]
    for k, h in zip(("C1_updrs", "C2_dne_dx", "C3_med", "C4_freezing"), holm(ps)): out[k]["holm"] = round(h, 4)
    return out


# ---------------- analysis 1: modules ----------------
def modules(D, M, rng, pool):
    plv, half = D["plv"], D["plv_half"]; nwin = M["n_win"]
    K, LAB = zip(*[cf.module_count(W) for W in plv]); K = np.array(K)
    res = {"k_counts": {int(k): int(np.sum(K == k)) for k in np.unique(K)}}
    res["k_by_cohort"] = {c: {int(k): int(np.sum((K == k) & (M["coh"] == c))) for k in np.unique(K)} for c in np.unique(M["coh"])}
    res["k_by_dne_group"] = {g: {int(k): int(np.sum((K == k) & (M["grp"] == g))) for k in np.unique(K)} for g in ("healthy-control", "parkinson", "other-diseases")}
    parts = {}
    for k, lab in zip(K, LAB):
        key = " | ".join(sorted("+".join(cf.SIG[i] for i in range(len(lab)) if lab[i] == c) for c in np.unique(lab)))
        parts[key] = parts.get(key, 0) + 1
    res["top_partitions"] = sorted(parts.items(), key=lambda t: -t[1])[:8]
    # how often each signal sits alone (its own module) and mean PLV of each signal to the others
    alone = np.array([[np.sum(lab == lab[i]) == 1 for i in range(len(lab))] for lab in LAB])
    res["signal_alone_rate"] = {cf.SIG[i]: round(float(alone[:, i].mean()), 3) for i in range(len(cf.SIG))}
    # reliability: odd vs even windows
    ok = nwin >= 4; ka = np.array([cf.module_count(h[0])[0] for h in half[ok]]); kb = np.array([cf.module_count(h[1])[0] for h in half[ok]])
    kap = wkappa(ka, kb); agree = float(np.mean(ka == kb)); null = np.array([wkappa(ka, rng.permutation(kb)) for _ in range(2000)])
    res["reliability"] = {"n_units": int(ok.sum()), "exact_agreement": round(agree, 3), "weighted_kappa": round(kap, 3),
                          "perm_p": float((1 + np.sum(null >= kap)) / 2001), "null_kappa_95": round(float(np.percentile(null, 95)), 3)}
    res["reliability"]["PASS"] = bool(kap >= 0.4 and res["reliability"]["perm_p"] < 0.05)
    # confounds
    def sp_rho(v): return round(float(np.corrcoef(rank(K), rank(v))[0, 1]), 3)
    res["confound_spearman"] = {"speed": sp_rho(M["speed"]), "cadence": sp_rho(M["cadence"]), "n_windows": sp_rho(nwin),
                                "arm_rom": sp_rho(D["rom"][:, :2].mean(1)), "trunk_yaw_rom": sp_rho(D["rom"][:, 8])}
    # residual after speed + cadence within cohort
    Kr = np.zeros(len(K))
    for c in np.unique(M["coh"]):
        m = M["coh"] == c; X = np.column_stack([np.ones(m.sum()), M["speed"][m], M["cadence"][m]]); Kr[m] = K[m] - X @ np.linalg.lstsq(X, K[m].astype(float), rcond=None)[0]
    res["clinical_raw_k"] = clinical(K.astype(float), M, rng, False)
    res["clinical_residual_k"] = clinical(Kr, M, rng, False)
    res["mean_k_by"] = {"dne": {g: round(float(K[(M["coh"] == "DNE") & (M["grp"] == g)].mean()), 3) for g in ("healthy-control", "parkinson", "other-diseases")}}
    return res, K, LAB


# ---------------- analysis 2: subtypes ----------------
def features18(D):
    n = len(D["plv"]); rows = [cf.pair_features(D["plv"][i], D["cm"][i], D["jit"][i], 1) for i in range(n)]
    names = [f"{p}:{s}" for p in cf.PAIR_TYPES for s in cf.STATS]; F = np.array([[r[k] for k in names] for r in rows])
    for j, nm in enumerate(names):
        if nm.endswith(":relph"):
            c = np.angle(np.mean(np.exp(1j * np.radians(F[:, j])))); F[:, j] = np.degrees(np.angle(np.exp(1j * (np.radians(F[:, j]) - c))))
    return F, names


def run_version(Fz, names, M, rng, pool, label):
    t0 = time.time(); mu, V, ev = pca(Fz); m = V.shape[0]; X = (Fz - mu) @ V.T
    G, b = bic_path(X, rng); khat = int(np.argmin(b)) + 1; dbic = float(b[0] - b.min())
    out = {"n_pc": m, "pc_var": [round(float(v), 3) for v in ev[:m]], "bic": [round(float(v), 1) for v in b], "k_bic": khat, "delta_bic_vs_1": round(dbic, 2)}
    sil = {}
    for k in range(2, KMAX + 1): sil[k] = round(silhouette(X, kmeans(X, k, rng)[0]), 3)
    out["kmeans_silhouette"] = sil; out["gap_k"], out["gap"] = gap_stat(X, rng)
    nulls = pool.map(_null_job, [(Fz, m, 1000 + i) for i in range(NNULL)])
    out["null_delta_bic_95"] = round(float(np.percentile(nulls, 95)), 2); out["null_k_ge2_rate"] = round(float(np.mean(np.array(nulls) > 0)), 3)
    out["null_p"] = float((1 + np.sum(np.array(nulls) >= dbic)) / (NNULL + 1))
    out["exists"] = bool(khat >= 2 and out["null_p"] < 0.05)
    print(label, "k", khat, "dBIC", round(dbic, 1), "null95", out["null_delta_bic_95"], "p", out["null_p"], round(time.time() - t0), "s", flush=True)
    kuse = khat if khat >= 2 else int(np.argmin(b[1:])) + 2          # for description when k=1, best k>=2
    out["k_described"] = kuse; g = G[kuse - 1]; lab = gmm_predict(g, X); out["sizes"] = {str(c): int(np.sum(lab == c)) for c in range(kuse)}
    # stability (person bootstrap)
    persons = np.unique(M["person"]); pidx = {q: np.where(M["person"] == q)[0] for q in persons}; jobs = []
    for i in range(NBOOT):
        r2 = np.random.default_rng(5000 + i); pick = r2.choice(persons, len(persons)); idx = np.concatenate([pidx[q] for q in pick]); jobs.append((X, kuse, idx, 5000 + i))
    B = pool.map(_boot_job, jobs); jac = np.zeros((NBOOT, kuse))
    for t, bl in enumerate(B):
        for c in range(kuse):
            A = lab == c; jac[t, c] = max(np.sum(A & (bl == d)) / max(np.sum(A | (bl == d)), 1) for d in np.unique(bl))
    out["jaccard"] = {str(c): round(float(jac[:, c].mean()), 3) for c in range(kuse)}
    jm = jac.mean(0); out["stability"] = "stable" if jm.min() >= 0.75 else ("weak" if jm.min() >= 0.6 else "unstable")
    # cohort / speed
    out["ami_cohort"] = round(ami(lab, M["coh"], rng), 3)
    out["cohort_table"] = {c: {str(k): int(np.sum((M["coh"] == c) & (lab == k))) for k in range(kuse)} for c in np.unique(M["coh"])}
    share = [sum(np.mean(lab[M["coh"] == c] == k) >= 0.10 for c in np.unique(M["coh"])) for k in range(kuse)]
    out["cohorts_with_share_ge10pct"] = {str(k): int(s) for k, s in enumerate(share)}
    tot = ((M["speed"] - M["speed"].mean()) ** 2).sum(); out["speed_eta2"] = round(float(sum(np.sum(lab == k) * (M["speed"][lab == k].mean() - M["speed"].mean()) ** 2 for k in range(kuse)) / tot), 3)
    out["speed_mean_by_cluster"] = {str(k): round(float(M["speed"][lab == k].mean()), 3) for k in range(kuse)}
    # leave-one-cohort-out prediction strength (cohorts with >= 20 units)
    ps = {}
    for c in np.unique(M["coh"]):
        te = np.where(M["coh"] == c)[0]
        if len(te) < 20: continue
        tr = np.where(M["coh"] != c)[0]; ps[c] = round(float(np.nanmedian(pool.map(_ps_job, [(X, kuse, tr, te, 9000 + i) for i in range(10)]))), 3)
    out["prediction_strength"] = ps
    out["not_cohort"] = bool(all(s >= 3 for s in share) and sum(v >= 0.8 for v in ps.values()) > len(ps) / 2)
    out["not_cohort_weak"] = bool(all(s >= 3 for s in share) and sum(v >= 0.6 for v in ps.values()) > len(ps) / 2)
    # description: Cohen d per feature (cluster vs rest)
    desc = {}
    for k in range(kuse):
        A = lab == k; d = (Fz[A].mean(0) - Fz[~A].mean(0)) / np.sqrt((Fz[A].var(0) * (A.sum() - 1) + Fz[~A].var(0) * ((~A).sum() - 1)) / (len(A) - 2))
        top = np.argsort(-np.abs(d))[:5]; desc[str(k)] = [(names[j], round(float(d[j]), 2)) for j in top]
    out["cohen_d_top"] = desc; out["describable"] = bool(all(abs(v[0][1]) >= 0.8 for v in desc.values()))
    out["meaningful"] = bool(out["exists"] and out["stability"] == "stable" and out["not_cohort"] and out["describable"])
    print(label, "stability", out["stability"], out["jaccard"], "AMI", out["ami_cohort"], "PS", ps, round(time.time() - t0), "s", flush=True)
    return out, lab, (mu, V, G[kuse - 1], X)


def dimensional(Fz, names, M, rng):
    mu, V, ev = pca(Fz); out = {}; Xs = (Fz - mu) @ V[:3].T
    for i in range(3):
        load = sorted(zip(names, V[i]), key=lambda t: -abs(t[1]))[:6]
        out[f"PC{i + 1}"] = {"var": round(float(ev[i]), 3), "top_loadings": [(n, round(float(v), 3)) for n, v in load],
                             "clinical": clinical(Xs[:, i].copy(), M, rng, False)}
    ps = [out[f"PC{i + 1}"]["clinical"][k]["p"] for i in range(3) for k in ("C1_updrs", "C2_dne_dx", "C3_med", "C4_freezing")]
    h = holm(ps); j = 0
    for i in range(3):
        for k in ("C1_updrs", "C2_dne_dx", "C3_med", "C4_freezing"): out[f"PC{i + 1}"]["clinical"][k]["holm12"] = round(h[j], 4); j += 1
    return out, Xs


def main(src, outp):
    t0 = time.time(); D = dict(np.load(src, allow_pickle=False)); meta = json.loads(str(D.pop("meta")))
    M = {"coh": np.array([m["cohort"] for m in meta]), "grp": np.array([m["group"] for m in meta]), "med": np.array([m["med"] for m in meta]),
         "person": np.array([f'{m["cohort"]}|{m["subject"]}' for m in meta]), "updrs": np.array([m["updrs"] for m in meta], float),
         "speed": np.array([m["speed"] for m in meta]), "cadence": np.array([m["cadence"] for m in meta]), "n_win": np.array([m["n_win"] for m in meta])}
    rng = np.random.default_rng(0); res = {"n_units": len(meta), "n_people": int(len(np.unique(M["person"])))}
    with Pool(4) as pool:
        res["analysis1_modules"], K, LAB = modules(D, M, rng, pool); print("A1", json.dumps(res["analysis1_modules"]["reliability"]), res["analysis1_modules"]["k_counts"], round(time.time() - t0), "s", flush=True)
        F, names = features18(D); res["feature_names"] = names; res["analysis2"] = {}; labs = {}; models = {}
        for v in ("V0", "V1", "V2"):
            Fz = adjust(F, M["speed"], M["cadence"], M["coh"], v); res["analysis2"][v], labs[v], models[v] = run_version(Fz, names, M, rng, pool, v)
        main_v = "V2" if res["analysis2"]["V2"]["meaningful"] else None
        res["designated"] = main_v or "none (V0 shown as exploratory)"
        res["clusters_clinical"] = clinical(labs[main_v or "V0"].astype(float), M, rng, True)
        res["clusters_clinical_V2_exploratory"] = clinical(labs["V2"].astype(float), M, rng, True)
        Fz2 = adjust(F, M["speed"], M["cadence"], M["coh"], "V2"); res["dimensional_V2"], Xs = dimensional(Fz2, names, M, rng)
    # unit table
    rows = []
    for i, m in enumerate(meta):
        rows.append({**{k: m[k] for k in ("cohort", "subject", "med", "group", "updrs", "speed", "cadence", "n_win")}, "modules_k": int(K[i]),
                     "cluster_V0": int(labs["V0"][i]), "cluster_V1": int(labs["V1"][i]), "cluster_V2": int(labs["V2"][i]),
                     **{f"V2_PC{j + 1}": round(float(Xs[i, j]), 4) for j in range(3)}})
    json.dump(rows, open(os.path.splitext(outp)[0] + "_units.json", "w"), indent=0, ensure_ascii=False)
    F0, _ = features18(D); refs = {n: float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians([cf.pair_features(D["plv"][i], D["cm"][i], D["jit"][i], 1)[n]
                                                                                                    for i in range(len(meta))])))))) for n in names if n.endswith(":relph")}
    mu0, V0, g0, _ = models["V0"]
    json.dump({"feature_names": names, "feature_mean": F0.mean(0).tolist(), "feature_sd": F0.std(0).tolist(), "relph_reference_deg": refs,
               "pca_mean": mu0.tolist(), "pca_components": V0.tolist(), "gmm_w": g0["w"].tolist(), "gmm_mu": g0["mu"].tolist(), "gmm_cov": g0["cov"].tolist(),
               "cluster_names": {"slow_loose": int(np.argmin([M["speed"][labs["V0"] == k].mean() for k in range(g0["k"])]))},
               "note": "CARE-PD V0 space: raw features z-scored with CARE-PD mean/sd; PCA; GMM k=2. Exploratory: speed-driven, not cohort-reproducible"},
              open(os.path.join(os.path.dirname(outp), "carepd_v0_model.json"), "w"), indent=0)
    mu, V, g, _ = models["V2"]
    json.dump({"feature_names": names, "pca_mean": mu.tolist(), "pca_components": V.tolist(), "gmm_w": g["w"].tolist(), "gmm_mu": g["mu"].tolist(),
               "gmm_cov": g["cov"].tolist(), "relph_reference_deg": {n: float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(
                   [cf.pair_features(D["plv"][i], D["cm"][i], D["jit"][i], 1)[n] for i in range(len(meta))])))))) for n in names if n.endswith(":relph")},
               "note": "CARE-PD V2 space: features adjusted within cohort for speed and cadence, z-scored; PCA; GMM"},
              open(os.path.join(os.path.dirname(outp), "carepd_v2_model.json"), "w"), indent=0)
    json.dump(res, open(outp, "w"), indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main(*sys.argv[1:3])
