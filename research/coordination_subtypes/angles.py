"""Extra angles from PLAN_angles.md (numpy only). Usage: python3 -I angles.py A|B|C|D out/units.npz out/strides.npz out/angles_X.json"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import analysis as A
from ts_extract import PAIRS_L, PAIRS_R, NPT
from ts_analysis import PAIR_DEF, unit_curves, KO, MIRROR

NP = 2000; TH = 2.0
PAIRS7 = list(PAIR_DEF.keys()); CH = ["cos", "sin", "dPD"]
CURVES = [(p, c) for p in PAIRS7 for c in CH]


def load(up, sp):
    D = dict(np.load(up)); meta = json.loads(str(D["meta"])); S = dict(np.load(sp)); n = len(meta)
    M = {"coh": np.array([m["cohort"] for m in meta]), "grp": np.array([m["group"] for m in meta]), "med": np.array([m["med"] for m in meta]),
         "person": np.array([f'{m["cohort"]}|{m["subject"]}' for m in meta]), "updrs": np.array([m["updrs"] for m in meta], float),
         "speed": np.array([m["speed"] for m in meta]), "cadence": np.array([m["cadence"] for m in meta])}
    return S, M, n


def resid(Y, sp, cad, coh):
    R = np.zeros_like(Y)
    for c in np.unique(coh):
        m = coh == c; X = np.column_stack([np.ones(m.sum()), sp[m], cad[m]]); R[m] = Y[m] - X @ np.linalg.lstsq(X, Y[m], rcond=None)[0]
    return R


def clusters(stat):
    """stat: (21*51,) -> list of (curve_idx, i0, i1, mass)."""
    out = []; S = stat.reshape(len(CURVES), NPT)
    for ci in range(len(CURVES)):
        v = S[ci]; i = 0
        while i < NPT:
            if abs(v[i]) >= TH:
                j = i
                while j + 1 < NPT and abs(v[j + 1]) >= TH and np.sign(v[j + 1]) == np.sign(v[i]): j += 1
                out.append((ci, i, j, float(np.abs(v[i:j + 1]).sum()))); i = j + 1
            else: i += 1
    return out


def maxmass(stat): c = clusters(stat); return max([m for *_, m in c], default=0.0)


def welch(Y, g):
    a, b = Y[g], Y[~g]; se = np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b)) + 1e-12; return (a.mean(0) - b.mean(0)) / se


def cohend(Y, g):
    a, b = Y[g], Y[~g]; sp = np.sqrt(((len(a) - 1) * a.var(0, ddof=1) + (len(b) - 1) * b.var(0, ddof=1)) / (len(a) + len(b) - 2)) + 1e-12
    return (a.mean(0) - b.mean(0)) / sp


def rankcols(Y): return np.argsort(np.argsort(Y, 0, kind="mergesort"), 0).astype(float)


def spearman_z(Y, y, coh):
    """Stouffer-combined within-cohort Spearman; returns (z, weighted rho)."""
    z = 0; rw = 0; K = 0; N = 0
    for c in np.unique(coh):
        m = coh == c
        if m.sum() < 5: continue
        R = rankcols(Y[m]); r = A.rank(y[m]); R = R - R.mean(0); r = r - r.mean()
        rho = (R * r[:, None]).sum(0) / (np.sqrt((R ** 2).sum(0) * (r ** 2).sum()) + 1e-12)
        z = z + rho * np.sqrt(m.sum() - 1); rw = rw + rho * m.sum(); K += 1; N += m.sum()
    return z / np.sqrt(K), rw / N


def report_clusters(stat, null, eff):
    res = []
    for ci, i0, i1, mass in clusters(stat):
        p = float((1 + np.sum(null >= mass)) / (len(null) + 1))
        if p < 0.2:
            e = eff.reshape(len(CURVES), NPT)[ci, i0:i1 + 1]
            res.append({"pair": CURVES[ci][0], "pair_ko": KO.get(CURVES[ci][0], CURVES[ci][0]), "channel": CURVES[ci][1], "cycle_pct": [2 * i0, 2 * i1],
                        "mass": round(mass, 1), "p_fw": round(p, 4), "peak_effect": round(float(e[np.argmax(np.abs(e))]), 2)})
    return sorted(res, key=lambda r: r["p_fw"])


def heatmap(path, title, eff, sig_clusters, vmax):
    cw, rh, ml, mt = 8, 14, 170, 50; W = ml + NPT * cw + 120; H = mt + len(CURVES) * rh + 40
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="10">', f'<rect width="{W}" height="{H}" fill="white"/>',
         f'<text x="10" y="18" font-size="13">{title}</text><text x="10" y="34">blue = lower in first group / negative, red = higher / positive; black box = family-wise p &lt; 0.05</text>']
    E = eff.reshape(len(CURVES), NPT)
    for r, (p, c) in enumerate(CURVES):
        y = mt + r * rh; s.append(f'<text x="{ml - 4}" y="{y + 10}" text-anchor="end">{p} · {c}</text>')
        for i in range(NPT):
            v = max(-1, min(1, E[r, i] / vmax)); col = (255, int(255 * (1 - v)), int(255 * (1 - v))) if v > 0 else (int(255 * (1 + v)), int(255 * (1 + v)), 255)
            s.append(f'<rect x="{ml + i * cw}" y="{y}" width="{cw}" height="{rh}" fill="rgb{col}"/>')
    for cl in sig_clusters:
        r = CURVES.index((cl["pair"], cl["channel"])); i0, i1 = cl["cycle_pct"][0] // 2, cl["cycle_pct"][1] // 2
        s.append(f'<rect x="{ml + i0 * cw}" y="{mt + r * rh}" width="{(i1 - i0 + 1) * cw}" height="{rh}" fill="none" stroke="black" stroke-width="2"/>')
    yb = mt + len(CURVES) * rh + 14
    s.append(f'<text x="{ml}" y="{yb}">0% (heel strike)</text><text x="{ml + NPT * cw}" y="{yb}" text-anchor="end">100%</text><text x="{ml + NPT * cw + 10}" y="{mt + 10}">scale ±{vmax}</text></svg>')
    open(path, "w").write("\n".join(s))


def flat(UC, idx): return np.concatenate([UC[p][idx] for p in PAIRS7], 1).reshape(len(idx), -1)


def angle_A(S, M, n, outp, figdir, only=None):
    nL = np.bincount(S["uL"], minlength=n); keep = nL >= 3; UC = unit_curves(S, n); rng = np.random.default_rng(1); res = {}
    contrasts = {"A1_dne_pd_vs_hc": (keep & (M["coh"] == "DNE") & np.isin(M["grp"], ["parkinson", "healthy-control"]), lambda m: M["grp"][m] == "parkinson"),
                 "A2_dne_other_vs_hc": (keep & (M["coh"] == "DNE") & np.isin(M["grp"], ["other-diseases", "healthy-control"]), lambda m: M["grp"][m] == "other-diseases"),
                 "A5_dne_pd_vs_other": (keep & (M["coh"] == "DNE") & np.isin(M["grp"], ["parkinson", "other-diseases"]), lambda m: M["grp"][m] == "parkinson"),
                 "A3_bmclab_freezers_vs_non_off": (keep & (M["coh"] == "BMCLab") & (M["med"] == "off"), lambda m: M["grp"][m] == "freezers")}
    for name, (m, gf) in contrasts.items():
        if only and name not in only: continue
        idx = np.where(m)[0]; Y0 = flat(UC, idx); g = gf(m); r = {"n_first": int(g.sum()), "n_second": int((~g).sum()),
                                                                  "speed_first": round(float(M["speed"][idx][g].mean()), 3), "speed_second": round(float(M["speed"][idx][~g].mean()), 3)}
        for ver, Y in (("raw", Y0), ("speed_adjusted", resid(Y0, M["speed"][idx], M["cadence"][idx], M["coh"][idx]))):
            st = welch(Y, g); null = np.array([maxmass(welch(Y, rng.permutation(g))) for _ in range(NP)]); cl = report_clusters(st, null, cohend(Y, g))
            r[ver] = {"clusters_p_lt_0.2": cl, "min_p_fw": min([c["p_fw"] for c in cl], default=1.0)}
            heatmap(os.path.join(figdir, f"{name}_{ver}.svg"), f"{name} ({ver}): pointwise Cohen d, first minus second", cohend(Y, g), [c for c in cl if c["p_fw"] < 0.05], 1.2)
        res[name] = r; print(name, r["n_first"], r["n_second"], "raw minp", r["raw"]["min_p_fw"], "adj minp", r["speed_adjusted"]["min_p_fw"], flush=True)
    if only: json.dump(res, open(outp, "w"), indent=1, ensure_ascii=False); return
    m = keep & np.isin(M["coh"], A.UPDRS_COH) & np.isfinite(M["updrs"]); idx = np.where(m)[0]; Y0 = flat(UC, idx); y = M["updrs"][idx]; coh = M["coh"][idx]; r = {"n": int(len(idx))}
    for ver, Y in (("raw", Y0), ("speed_adjusted", resid(Y0, M["speed"][idx], M["cadence"][idx], coh))):
        z, rho = spearman_z(Y, y, coh); null = []
        for _ in range(NP):
            yp = y.copy()
            for c in np.unique(coh): ii = np.where(coh == c)[0]; yp[ii] = y[rng.permutation(ii)]
            null.append(maxmass(spearman_z(Y, yp, coh)[0]))
        cl = report_clusters(z, np.array(null), rho); r[ver] = {"clusters_p_lt_0.2": cl, "min_p_fw": min([c["p_fw"] for c in cl], default=1.0)}
        heatmap(os.path.join(figdir, f"A4_updrs_{ver}.svg"), f"A4 UPDRS ({ver}): pointwise within-cohort Spearman rho", rho, [c for c in cl if c["p_fw"] < 0.05], 0.5)
    res["A4_updrs"] = r; print("A4", r["n"], "raw minp", r["raw"]["min_p_fw"], "adj minp", r["speed_adjusted"]["min_p_fw"], flush=True)
    names = ["A1_dne_pd_vs_hc", "A2_dne_other_vs_hc", "A3_bmclab_freezers_vs_non_off", "A4_updrs"]
    h = A.holm([res[k]["speed_adjusted"]["min_p_fw"] for k in names]); res["holm_over_4_contrasts_speed_adjusted"] = dict(zip(names, [round(v, 4) for v in h]))
    json.dump(res, open(outp, "w"), indent=1, ensure_ascii=False); print(res["holm_over_4_contrasts_speed_adjusted"])


def angle_B(S, M, n, outp, figdir):
    nL = np.bincount(S["uL"], minlength=n); keep = nL >= 3; UC = unit_curves(S, n); rng = np.random.default_rng(2)
    b = keep & (M["coh"] == "BMCLab"); ppl = [q for q in np.unique(M["person"][b]) if {"on", "off"} <= set(M["med"][b & (M["person"] == q)])]
    on = np.array([np.where(b & (M["person"] == q) & (M["med"] == "on"))[0][0] for q in ppl]); off = np.array([np.where(b & (M["person"] == q) & (M["med"] == "off"))[0][0] for q in ppl])
    Yon, Yoff = flat(UC, on), flat(UC, off); Dd = Yon - Yoff; dsp = M["speed"][on] - M["speed"][off]; dcad = M["cadence"][on] - M["cadence"][off]
    res = {"n_people": len(ppl), "speed_off": round(float(M["speed"][off].mean()), 3), "speed_on": round(float(M["speed"][on].mean()), 3),
           "cadence_off": round(float(M["cadence"][off].mean()), 1), "cadence_on": round(float(M["cadence"][on].mean()), 1),
           "freezers": int(np.sum(M["grp"][on] == "freezers"))}

    def t_raw(s): d = Dd * s[:, None]; return d.mean(0) / (d.std(0, ddof=1) / np.sqrt(len(d)) + 1e-12)

    def t_adj(s):
        X = np.column_stack([s, dsp * s, dcad * s]); d = Dd * s[:, None]; B, *_ = np.linalg.lstsq(X, d, rcond=None); e = d - X @ B
        s2 = (e ** 2).sum(0) / (len(d) - 3); XtXi = np.linalg.inv(X.T @ X); return B[0] / (np.sqrt(s2 * XtXi[0, 0]) + 1e-12), B[0]
    one = np.ones(len(ppl))
    for ver in ("raw", "speed_adjusted"):
        if ver == "raw": st = t_raw(one); eff = Dd.mean(0) / (Dd.std(0, ddof=1) + 1e-12); null = np.array([maxmass(t_raw(rng.choice([-1, 1], len(ppl)))) for _ in range(NP)])
        else:
            st, b0 = t_adj(one); eff = b0 / (Dd.std(0, ddof=1) + 1e-12); null = np.array([maxmass(t_adj(rng.choice([-1.0, 1.0], len(ppl)))[0]) for _ in range(NP)])
        cl = report_clusters(st, null, eff); res[ver] = {"clusters_p_lt_0.2": cl, "min_p_fw": min([c["p_fw"] for c in cl], default=1.0)}
        heatmap(os.path.join(figdir, f"B_off_to_on_{ver}.svg"), f"B BMCLab ON minus OFF ({ver}): paired effect size (dz)", eff, [c for c in cl if c["p_fw"] < 0.05], 1.0)
    # descriptive: does ON move toward DNE healthy-control mean in surviving clusters?
    hc = np.where(keep & (M["coh"] == "DNE") & (M["grp"] == "healthy-control"))[0]; Yhc = flat(UC, hc).mean(0); norm = []
    for c in res["speed_adjusted"]["clusters_p_lt_0.2"]:
        ci = CURVES.index((c["pair"], c["channel"])); sl = slice(ci * NPT + c["cycle_pct"][0] // 2, ci * NPT + c["cycle_pct"][1] // 2 + 1)
        norm.append({**{k: c[k] for k in ("pair", "channel", "cycle_pct")}, "off": round(float(Yoff[:, sl].mean()), 3), "on": round(float(Yon[:, sl].mean()), 3), "dne_hc": round(float(Yhc[sl].mean()), 3)})
    res["toward_healthy_descriptive"] = norm
    json.dump(res, open(outp, "w"), indent=1, ensure_ascii=False); print(json.dumps({k: res[k] for k in res if k not in ("raw", "speed_adjusted")}, ensure_ascii=False)); print("raw", res["raw"]["min_p_fw"], "adj", res["speed_adjusted"]["min_p_fw"])


def _score_clinical(scores, names, M, idx, rng, outp, extra):
    Ms = {k: v[idx] for k, v in M.items()}; res = {**extra, "tests": {}}; allp = []
    for nm in names:
        s = resid(scores[nm][:, None], Ms["speed"], Ms["cadence"], Ms["coh"])[:, 0]; c = A.clinical(s, Ms, rng, False); res["tests"][nm] = c
        allp += [c[k]["p"] for k in ("C1_updrs", "C2_dne_dx", "C3_med", "C4_freezing")]
    h = A.holm(allp); i = 0
    for nm in names:
        for k in ("C1_updrs", "C2_dne_dx", "C3_med", "C4_freezing"): res["tests"][nm][k]["holm_all"] = round(h[i], 4); i += 1
        print(nm, {k: (res["tests"][nm][k]["p"], res["tests"][nm][k]["holm_all"]) for k in ("C1_updrs", "C2_dne_dx", "C3_med", "C4_freezing")}, flush=True)
    json.dump(res, open(outp, "w"), indent=1, ensure_ascii=False, default=float)


def angle_C(S, M, n, outp, figdir):
    rng = np.random.default_rng(3); nL = np.bincount(S["uL"], minlength=n); nR = np.bincount(S["uR"], minlength=n); idx = np.where((nL >= 3) & (nR >= 3))[0]
    sided = {"hip_knee": (("L_hip", "L_knee"), ("R_hip", "R_knee")), "knee_ankle": (("L_knee", "L_ankle"), ("R_knee", "R_ankle")),
             "arm_opp_hip": (("R_arm", "L_hip"), ("L_arm", "R_hip")), "pelvis_hip": (("pelvis_yaw", "L_hip"), ("pelvis_yaw", "R_hip"))}
    scores = {}; rel = {}
    for nm, (pl, pr) in sided.items():
        jl, jr = PAIRS_L.index(pl), PAIRS_R.index(pr); sc = np.zeros(n); h1 = np.zeros(n); h2 = np.zeros(n)
        for u in idx:
            L = S["CL"][S["uL"] == u, jl].reshape(-1, 3 * NPT); R = (S["CR"][S["uR"] == u, jr] * (np.array([-1.0, -1.0, 1.0])[:, None] if pr in MIRROR else 1.0)).reshape(-1, 3 * NPT)
            def asym(a, b): return float(np.mean((a.mean(0) - b.mean(0)) ** 2 - a.var(0, ddof=1) / len(a) - b.var(0, ddof=1) / len(b)))
            sc[u] = asym(L, R)
            if len(L) >= 6 and len(R) >= 6: h1[u] = asym(L[0::2], R[0::2]); h2[u] = asym(L[1::2], R[1::2])
            else: h1[u] = h2[u] = np.nan
        ok = np.isfinite(h1[idx]); rel[nm] = {"split_half_spearman": round(float(np.corrcoef(A.rank(h1[idx][ok]), A.rank(h2[idx][ok]))[0, 1]), 3), "n_units_for_reliability": int(ok.sum())}
        scores[nm] = sc[idx]; print(nm, rel[nm], flush=True)
    names = [k for k in sided if rel[k]["split_half_spearman"] >= 0.5]
    _score_clinical(scores, names, M, idx, rng, outp, {"n_units": int(len(idx)), "reliability": rel, "passed_reliability": names,
                                                       "mean_by_cohort": {k: {c: round(float(np.mean(scores[k][M["coh"][idx] == c])), 4) for c in np.unique(M["coh"][idx])} for k in sided}})


def angle_D(S, M, n, outp, figdir):
    rng = np.random.default_rng(4); nL = np.bincount(S["uL"], minlength=n); idx = np.where(nL >= 6)[0]; scores = {}; rel = {}
    for nm, parts in PAIR_DEF.items():
        side, pr = parts[0]; j = PAIRS_L.index(pr); sc = np.zeros(n); h1 = np.full(n, np.nan); h2 = np.full(n, np.nan)
        for u in idx:
            C = S["CL"][S["uL"] == u, j].reshape(-1, 3 * NPT); k = len(C)
            sc[u] = np.mean([C[rng.choice(k, 6, replace=False)].std(0, ddof=1).mean() for _ in range(50)])
            p = rng.permutation(k); a, b = C[p[:k // 2]], C[p[k // 2:]]; sz = 6 if min(len(a), len(b)) >= 6 else 3
            h1[u] = np.mean([a[rng.choice(len(a), sz, replace=False)].std(0, ddof=1).mean() for _ in range(25)])
            h2[u] = np.mean([b[rng.choice(len(b), sz, replace=False)].std(0, ddof=1).mean() for _ in range(25)])
        rel[nm] = {"split_half_spearman": round(float(np.corrcoef(A.rank(h1[idx]), A.rank(h2[idx]))[0, 1]), 3)}; scores[nm] = sc[idx]; print(nm, rel[nm], flush=True)
    names = [k for k in PAIR_DEF if rel[k]["split_half_spearman"] >= 0.5]
    Mi = {k: v[idx] for k, v in M.items()}
    sp_rho = {k: round(float(np.corrcoef(A.rank(scores[k]), A.rank(Mi["speed"]))[0, 1]), 3) for k in PAIR_DEF}
    _score_clinical(scores, names, M, idx, rng, outp, {"n_units": int(len(idx)), "excluded_fewer_than_6_strides": int(np.sum((nL >= 3) & (nL < 6))), "reliability": rel,
                                                       "passed_reliability": names, "spearman_with_speed_raw": sp_rho,
                                                       "mean_by_cohort": {k: {c: round(float(np.mean(scores[k][Mi["coh"] == c])), 4) for c in np.unique(Mi["coh"])} for k in PAIR_DEF}})


def angle_F(S, M, n, outp, figdir):
    rng = np.random.default_rng(6); nL = np.bincount(S["uL"], minlength=n)
    cols = [PAIRS_L.index(p) for p in [("L_hip", "L_knee"), ("L_knee", "L_ankle"), ("L_hip", "R_hip"), ("L_arm", "R_arm"), ("R_arm", "L_hip"), ("thorax_yaw", "pelvis_yaw"), ("pelvis_yaw", "L_hip")]]
    dsd = np.array([S["dL"][S["uL"] == u].std() if nL[u] >= 2 else 0 for u in range(n)]); ok = np.where((nL >= 6) & (dsd >= 0.02))[0]
    B = np.zeros((len(ok), len(cols) * 3 * NPT)); dmean = np.zeros(len(ok)); Ymean = np.zeros_like(B)
    for i, u in enumerate(ok):
        m = S["uL"] == u; C = S["CL"][m][:, cols].reshape(m.sum(), -1).astype(float); d = S["dL"][m]; dc = d - d.mean()
        B[i] = (dc @ (C - C.mean(0))) / (dc @ dc) * 0.1; dmean[i] = d.mean(); Ymean[i] = C.mean(0)
    Mi = {k: v[ok] for k, v in M.items()}; res = {"n_units": int(len(ok)), "by_cohort": {c: int(np.sum(Mi["coh"] == c)) for c in np.unique(Mi["coh"])},
                                                  "stride_sd_median_s": round(float(np.median(dsd[ok])), 3)}
    def t1(s): b = B * s[:, None]; return b.mean(0) / (b.std(0, ddof=1) / np.sqrt(len(b)) + 1e-12)
    st = t1(np.ones(len(ok))); null = np.array([maxmass(t1(rng.choice([-1.0, 1.0], len(ok)))) for _ in range(NP)])
    eff = B.mean(0) / (B.std(0, ddof=1) + 1e-12); cl = report_clusters(st, null, eff); res["F1_mean_slope"] = {"clusters_p_lt_0.2": cl, "n_sig": int(sum(c["p_fw"] < 0.05 for c in cl))}
    heatmap(os.path.join(figdir, "F1_within_person_slope.svg"), "F1 within-person change per +0.1 s stride time (effect size)", eff, [c for c in cl if c["p_fw"] < 0.05], 1.0)
    # F2 between-person slope (within cohort) using unit mean curves vs mean stride time
    def between(idx):
        num = np.zeros(B.shape[1]); den = 0.0
        for c in np.unique(Mi["coh"][idx]):
            ii = idx[Mi["coh"][idx] == c]
            if len(ii) < 5: continue
            dc = dmean[ii] - dmean[ii].mean(); num += dc @ (Ymean[ii] - Ymean[ii].mean(0)); den += dc @ dc
        return num / den * 0.1
    def cos(a, b): return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    allidx = np.arange(len(ok)); obs = cos(B.mean(0), between(allidx)); boots = []
    for _ in range(1000):
        bi = rng.choice(len(ok), len(ok)); boots.append(cos(B[bi].mean(0), between(bi)))
    res["F2_cosine_within_vs_between"] = {"cosine": round(obs, 3), "ci95": [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)],
                                          "norm_within": round(float(np.linalg.norm(B.mean(0))), 3), "norm_between": round(float(np.linalg.norm(between(allidx))), 3)}
    # F3 clinical on speed-adjusted slopes
    R = resid(B, Mi["speed"], Mi["cadence"], Mi["coh"]); F3 = {}
    m = np.isin(Mi["coh"], A.UPDRS_COH) & np.isfinite(Mi["updrs"]); idx = np.where(m)[0]; y = Mi["updrs"][idx]; coh = Mi["coh"][idx]
    z, rho = spearman_z(R[idx], y, coh); null = []
    for _ in range(NP):
        yp = y.copy()
        for c in np.unique(coh): ii = np.where(coh == c)[0]; yp[ii] = y[rng.permutation(ii)]
        null.append(maxmass(spearman_z(R[idx], yp, coh)[0]))
    cl = report_clusters(z, np.array(null), rho); F3["updrs"] = {"n": int(len(idx)), "clusters_p_lt_0.2": cl, "min_p_fw": min([c["p_fw"] for c in cl], default=1.0)}
    b = (Mi["coh"] == "BMCLab") & (Mi["med"] == "off"); idx = np.where(b)[0]; g = Mi["grp"][idx] == "freezers"
    st = welch(R[idx], g); null = np.array([maxmass(welch(R[idx], rng.permutation(g))) for _ in range(NP)]); cl = report_clusters(st, null, cohend(R[idx], g))
    F3["freezers_vs_non_off"] = {"n_first": int(g.sum()), "n_second": int((~g).sum()), "clusters_p_lt_0.2": cl, "min_p_fw": min([c["p_fw"] for c in cl], default=1.0)}
    d = np.where((Mi["coh"] == "DNE") & np.isin(Mi["grp"], ["parkinson", "healthy-control"]))[0]; gd = Mi["grp"][d] == "parkinson"
    if gd.sum() >= 10 and (~gd).sum() >= 10:
        st = welch(R[d], gd); null = np.array([maxmass(welch(R[d], rng.permutation(gd))) for _ in range(NP)]); cl = report_clusters(st, null, cohend(R[d], gd))
        F3["dne_pd_vs_hc"] = {"n_first": int(gd.sum()), "n_second": int((~gd).sum()), "clusters_p_lt_0.2": cl, "min_p_fw": min([c["p_fw"] for c in cl], default=1.0)}
    else: F3["dne_pd_vs_hc"] = {"skipped": f"PD {int(gd.sum())}, HC {int((~gd).sum())} units with >=6 strides"}
    keys = [k for k in F3 if "min_p_fw" in F3[k]]; h = A.holm([F3[k]["min_p_fw"] for k in keys]); res["F3"] = F3; res["F3_holm"] = dict(zip(keys, [round(v, 4) for v in h]))
    json.dump(res, open(outp, "w"), indent=1, ensure_ascii=False); print(json.dumps(res, ensure_ascii=False)[:3000])


def walk_speeds():
    """speed of each walk in the order ts_extract used (items(trackB out) + items(out_dne))."""
    base = os.path.join(HERE, "..", "trackB_carepd"); sp = []
    for src in (os.path.join(base, "out"), os.path.join(base, "out_dne")):
        recs = json.load(open(os.path.join(src, "records.json"))); key = {(r["cohort"], f'{r["subject"]}/{r["walk"]}'): r for r in recs}
        for f in sorted(os.listdir(src)):
            if not f.startswith("joints_"): continue
            c = f[len("joints_"):-4]; ids = np.load(os.path.join(src, f), allow_pickle=True)["ids"]
            for i in ids:
                r = key[(c, str(i))]
                if "error" not in r: sp.append(r["speed"])
    return np.array(sp)


def angle_G(S, M, n, outp, figdir):
    rng = np.random.default_rng(7); wsp = walk_speeds(); cols = [PAIRS_L.index(p) for p in [("L_hip", "L_knee"), ("L_knee", "L_ankle"), ("L_hip", "R_hip"), ("L_arm", "R_arm"), ("R_arm", "L_hip"), ("thorax_yaw", "pelvis_yaw"), ("pelvis_yaw", "L_hip")]]
    uL, wL = S["uL"], S["wL"]; Bs, units, nw = [], [], []
    for u in np.unique(uL):
        m = uL == u; ws = [w for w in np.unique(wL[m]) if np.sum(m & (wL == w)) >= 3]
        if len(ws) < 2: continue
        v = wsp[ws]
        if v.max() - v.min() < 0.1: continue
        Yw = np.array([S["CL"][m & (wL == w)][:, cols].reshape(-1, len(cols) * 3 * NPT).mean(0) for w in ws]); vc = v - v.mean()
        Bs.append(vc @ (Yw - Yw.mean(0)) / (vc @ vc) * 0.1); units.append(u); nw.append(len(ws))
    B = np.array(Bs); units = np.array(units); Mi = {k: v[units] for k, v in M.items()}
    res = {"n_units": int(len(units)), "by_cohort": {c: int(np.sum(Mi["coh"] == c)) for c in np.unique(Mi["coh"])}, "walks_per_unit_median": float(np.median(nw)),
           "check_walk_speed_vs_unit_speed_r": None}
    def t1(s): b = B * s[:, None]; return b.mean(0) / (b.std(0, ddof=1) / np.sqrt(len(b)) + 1e-12)
    st = t1(np.ones(len(units))); null = np.array([maxmass(t1(rng.choice([-1.0, 1.0], len(units)))) for _ in range(NP)])
    eff = B.mean(0) / (B.std(0, ddof=1) + 1e-12); cl = report_clusters(st, null, eff); res["G1_mean_slope"] = {"clusters_p_lt_0.2": cl, "n_sig": int(sum(c["p_fw"] < 0.05 for c in cl))}
    heatmap(os.path.join(figdir, "G1_within_person_walk_speed_slope.svg"), "G1 within-person change per +0.1 m/s walk speed (effect size)", eff, [c for c in cl if c["p_fw"] < 0.05], 1.0)
    slope = B.mean(0); nL = np.bincount(uL, minlength=n); G2 = {}
    for name, ga, gb in [("pd_minus_hc", "parkinson", "healthy-control"), ("other_minus_hc", "other-diseases", "healthy-control"), ("pd_minus_other", "parkinson", "other-diseases")]:
        ia = np.where((M["coh"] == "DNE") & (M["grp"] == ga) & (nL >= 3))[0]; ib = np.where((M["coh"] == "DNE") & (M["grp"] == gb) & (nL >= 3))[0]
        um = lambda idx: np.array([S["CL"][uL == u][:, cols].reshape(-1, len(cols) * 3 * NPT).mean(0) for u in idx])
        Ya, Yb = um(ia), um(ib); diff = Ya.mean(0) - Yb.mean(0); dv = M["speed"][ia].mean() - M["speed"][ib].mean(); pred = slope * dv / 0.1
        Y = np.vstack([Ya, Yb]); lab = np.r_[np.ones(len(ia)), np.zeros(len(ib))].astype(bool); noise = np.median([np.sum((Y[p].mean(0) - Y[~p].mean(0)) ** 2) for p in [rng.permutation(lab) for _ in range(500)]])
        G2[name] = {"speed_diff": round(float(dv), 3), "cosine": round(float(diff @ pred / (np.linalg.norm(diff) * np.linalg.norm(pred) + 1e-12)), 3),
                    "fraction_explained": round(float(1 - np.sum((diff - pred) ** 2) / np.sum(diff ** 2)), 3), "diff_sq": round(float(np.sum(diff ** 2)), 2), "perm_noise_sq_median": round(float(noise), 2)}
    res["G2"] = G2
    R = resid(B, Mi["speed"], Mi["cadence"], Mi["coh"]); m = np.isin(Mi["coh"], A.UPDRS_COH) & np.isfinite(Mi["updrs"]); idx = np.where(m)[0]
    if len(idx) >= 20:
        y = Mi["updrs"][idx]; coh = Mi["coh"][idx]; z, rho = spearman_z(R[idx], y, coh); null = []
        for _ in range(NP):
            yp = y.copy()
            for c in np.unique(coh): ii = np.where(coh == c)[0]; yp[ii] = y[rng.permutation(ii)]
            null.append(maxmass(spearman_z(R[idx], yp, coh)[0]))
        cl = report_clusters(z, np.array(null), rho); res["G3_updrs"] = {"n": int(len(idx)), "clusters_p_lt_0.2": cl, "min_p_fw": min([c["p_fw"] for c in cl], default=1.0)}
    json.dump(res, open(outp, "w"), indent=1, ensure_ascii=False); print(json.dumps(res, ensure_ascii=False)[:3000])


if __name__ == "__main__":
    which, up, sp, outp = sys.argv[1:5]; S, M, n = load(up, sp); figdir = os.path.join(os.path.dirname(outp), "figs_angles"); os.makedirs(figdir, exist_ok=True)
    {"A5": lambda *a: angle_A(*a, only=["A5_dne_pd_vs_other"]), "A": angle_A, "B": angle_B, "C": angle_C, "D": angle_D, "F": angle_F, "G": angle_G}[which](S, M, n, outp, figdir)
