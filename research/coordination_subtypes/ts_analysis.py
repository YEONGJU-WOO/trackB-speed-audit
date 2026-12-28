"""Curve-shape clustering of stride-normalised ERP curves, as fixed in PLAN_timeseries.md (numpy only).
Usage: OMP_NUM_THREADS=1 python3 -I ts_analysis.py out/units.npz out/strides.npz out/ts_result.json"""
import os, sys, json, time
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import coord_features as cf
import analysis as A
from ts_extract import PAIRS_L, PAIRS_R, NPT

NNULL_P = 20
PAIR_DEF = {  # name: list of (side, pair) contributing strides
    "hip_knee": [("L", ("L_hip", "L_knee")), ("R", ("R_hip", "R_knee"))],
    "knee_ankle": [("L", ("L_knee", "L_ankle")), ("R", ("R_knee", "R_ankle"))],
    "hip_hip": [("L", ("L_hip", "R_hip"))],
    "arm_arm": [("L", ("L_arm", "R_arm"))],
    "arm_opp_hip": [("L", ("R_arm", "L_hip")), ("R", ("L_arm", "R_hip"))],
    "thorax_pelvis": [("L", ("thorax_yaw", "pelvis_yaw"))],
    "pelvis_hip": [("L", ("pelvis_yaw", "L_hip")), ("R", ("pelvis_yaw", "R_hip"))],
}
SETS = {"hip_knee": ["hip_knee"], "knee_ankle": ["knee_ankle"], "hip_hip": ["hip_hip"], "arm_arm": ["arm_arm"],
        "arm_opp_hip": ["arm_opp_hip"], "thorax_pelvis": ["thorax_pelvis"],
        "chain_hip_knee_ankle": ["hip_knee", "knee_ankle"], "chain_thorax_pelvis_hip": ["thorax_pelvis", "pelvis_hip"],
        "all_pairs": ["hip_knee", "knee_ankle", "hip_hip", "arm_arm", "arm_opp_hip", "thorax_pelvis"]}
KO = {"hip_knee": "고관절–무릎", "knee_ankle": "무릎–발목", "hip_hip": "좌우 고관절", "arm_arm": "좌우 팔", "arm_opp_hip": "팔–반대쪽 고관절",
      "thorax_pelvis": "흉곽–골반 회전", "pelvis_hip": "골반 회전–고관절", "chain_hip_knee_ankle": "고관절–무릎–발목 사슬",
      "chain_thorax_pelvis_hip": "흉곽–골반–고관절 사슬", "all_pairs": "6쌍 전체"}
CH = ["cos", "sin", "dPD"]
# Pelvis yaw is one signed signal, so its phase relative to the right hip is the mirror (+pi) of its phase relative to the left hip.
MIRROR = {("pelvis_yaw", "R_hip")}


def unit_curves(S, n_units):
    out = {}
    for name, parts in PAIR_DEF.items():
        acc = np.zeros((n_units, 3, NPT)); cnt = np.zeros(n_units)
        for side, pr in parts:
            prs = PAIRS_L if side == "L" else PAIRS_R; j = prs.index(pr); C, u = S[f"C{side}"], S[f"u{side}"]
            X = C[:, j].astype(float)
            if pr in MIRROR: X = X * np.array([-1.0, -1.0, 1.0])[None, :, None]  # yaw is signed: mirror right side (phase + pi)
            np.add.at(acc, u, X); np.add.at(cnt, u, 1)
        out[name] = acc / np.maximum(cnt, 1)[:, None, None]
    return out


def _null_scores(args):
    X, seed, kmax, ninit = args; rng = np.random.default_rng(seed); Z = A.copula_sample(X, rng)
    b = [A.gmm_fit(Z, k, rng, n_init=ninit)["bic"] for k in range(1, kmax + 1)]; return float(b[0] - min(b))


def adjust_curves(Y, sp, cad, coh, mode):
    if mode == "V0": return Y.copy()
    if mode == "V1":
        X = np.column_stack([np.ones(len(sp)), A.hinge(sp, np.percentile(sp, [20, 40, 60, 80])), A.hinge(cad, np.percentile(cad, [25, 50, 75]))])
        return Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]
    R = np.zeros_like(Y)
    for c in np.unique(coh):
        m = coh == c; X = np.column_stack([np.ones(m.sum()), sp[m], cad[m]]); r = Y[m] - X @ np.linalg.lstsq(X, Y[m], rcond=None)[0]; R[m] = r / r.std()
    return R


def regions(d, names_blocks):
    """d: pointwise Cohen d over the flattened curve set; returns list of (pair, channel, start%, end%, peak d)."""
    out = []
    for b, (pair, ch) in enumerate(names_blocks):
        v = d[b * NPT:(b + 1) * NPT]; big = np.abs(v) >= 0.8; i = 0
        while i < NPT:
            if big[i]:
                j = i
                while j + 1 < NPT and big[j + 1] and np.sign(v[j + 1]) == np.sign(v[i]): j += 1
                if j - i + 1 >= 6: out.append((pair, ch, 2 * i, 2 * j, round(float(v[i:j + 1][np.argmax(np.abs(v[i:j + 1]))]), 2)))
                i = j + 1
            else: i += 1
    return out


def run_set(Y, blocks, M, rng, pool, label):
    t0 = time.time(); mu, V, ev = A.pca(Y); X = (Y - mu) @ V.T; m = V.shape[0]
    G, b = A.bic_path(X, rng); khat = int(np.argmin(b)) + 1; dbic = float(b[0] - b.min())
    out = {"n_pc": m, "pc_var": [round(float(v), 3) for v in ev[:m]], "bic": [round(float(v), 1) for v in b], "k_bic": khat, "delta_bic_vs_1": round(dbic, 2)}
    out["kmeans_silhouette"] = {k: round(A.silhouette(X, A.kmeans(X, k, rng)[0]), 3) for k in range(2, 5)}
    out["gap_k"], _ = A.gap_stat(X, rng, B=10)
    nulls = pool.map(_null_scores, [(X, 2000 + i, A.KMAX, A.NINIT) for i in range(A.NNULL)])
    out["null_delta_bic_95"] = round(float(np.percentile(nulls, 95)), 2); out["null_k_ge2_rate"] = round(float(np.mean(np.array(nulls) > 0)), 3)
    out["null_p"] = float((1 + np.sum(np.array(nulls) >= dbic)) / (A.NNULL + 1)); out["exists"] = bool(khat >= 2 and out["null_p"] < 0.05)
    kuse = khat if khat >= 2 else int(np.argmin(b[1:])) + 2; out["k_described"] = kuse; lab = A.gmm_predict(G[kuse - 1], X)
    out["sizes"] = {str(c): int(np.sum(lab == c)) for c in range(kuse)}
    persons = np.unique(M["person"]); pidx = {q: np.where(M["person"] == q)[0] for q in persons}; jobs = []
    for i in range(A.NBOOT):
        r2 = np.random.default_rng(5000 + i); pick = r2.choice(persons, len(persons)); jobs.append((X, kuse, np.concatenate([pidx[q] for q in pick]), 5000 + i))
    Bl = pool.map(A._boot_job, jobs); jac = np.zeros((A.NBOOT, kuse))
    for t, bl in enumerate(Bl):
        for c in range(kuse):
            S_ = lab == c; jac[t, c] = max(np.sum(S_ & (bl == d)) / max(np.sum(S_ | (bl == d)), 1) for d in np.unique(bl))
    jm = jac.mean(0); out["jaccard"] = {str(c): round(float(jm[c]), 3) for c in range(kuse)}
    out["stability"] = "stable" if jm.min() >= 0.75 else ("weak" if jm.min() >= 0.6 else "unstable")
    out["ami_cohort"] = round(A.ami(lab, M["coh"], rng), 3)
    out["cohort_table"] = {c: {str(k): int(np.sum((M["coh"] == c) & (lab == k))) for k in range(kuse)} for c in np.unique(M["coh"])}
    share = [sum(np.mean(lab[M["coh"] == c] == k) >= 0.10 for c in np.unique(M["coh"])) for k in range(kuse)]
    ps = {}
    for c in np.unique(M["coh"]):
        te = np.where(M["coh"] == c)[0]
        if len(te) < 20: continue
        tr = np.where(M["coh"] != c)[0]; ps[str(c)] = round(float(np.nanmedian(pool.map(A._ps_job, [(X, kuse, tr, te, 9000 + i) for i in range(10)]))), 3)
    out["prediction_strength"] = ps; out["cohorts_with_share_ge10pct"] = [int(s) for s in share]
    out["not_cohort"] = bool(all(s >= 3 for s in share) and sum(v >= 0.8 for v in ps.values()) > len(ps) / 2)
    tot = ((M["speed"] - M["speed"].mean()) ** 2).sum()
    out["speed_eta2"] = round(float(sum(np.sum(lab == k) * (M["speed"][lab == k].mean() - M["speed"].mean()) ** 2 for k in range(kuse)) / tot), 3)
    out["speed_mean_by_cluster"] = {str(k): round(float(M["speed"][lab == k].mean()), 3) for k in range(kuse)}
    desc = {}
    for k in range(kuse):
        S_ = lab == k; d = (Y[S_].mean(0) - Y[~S_].mean(0)) / np.sqrt((Y[S_].var(0) * (S_.sum() - 1) + Y[~S_].var(0) * ((~S_).sum() - 1)) / (len(S_) - 2) + 1e-12)
        desc[str(k)] = regions(d, blocks)
    out["regions_absd_ge_0.8"] = desc; out["describable"] = bool(all(len(v) > 0 for v in desc.values()))
    out["meaningful"] = bool(out["exists"] and out["stability"] == "stable" and out["not_cohort"] and out["describable"])
    print(label, "k", khat, "dBIC", round(dbic, 1), "null95", out["null_delta_bic_95"], "stab", out["stability"], out["jaccard"], "PS", ps,
          "eta2", out["speed_eta2"], "meaningful", out["meaningful"], round(time.time() - t0), "s", flush=True)
    return out, lab


def within_person(S, curves_fn, ok_units, M, rng, pool, label):
    """curves_fn(C) -> (n_strides, p) flattened curves for LEFT strides."""
    u = S["uL"]; w = S["wL"]; sel = np.isin(u, ok_units); Y = curves_fn(S["CL"][sel]); uu, ww = u[sel], w[sel]
    Y = Y / Y.std(0).mean(); mu, V, ev = A.pca(Y); X = ((Y - mu) @ V[:3].T)
    res = {"n_units": int(len(ok_units)), "n_strides": int(len(Y)), "pc_var": [round(float(v), 3) for v in ev[:3]]}; multi = {}; amis = []
    jobs = []
    for q in ok_units:
        Xq = X[uu == q]; jobs += [(Xq, 7000 + int(q) * 100 + i, 3, 5) for i in range(NNULL_P)]
    nul = np.array(pool.map(_null_scores, jobs)).reshape(len(ok_units), NNULL_P)
    for i, q in enumerate(ok_units):
        Xq = X[uu == q]; G = [A.gmm_fit(Xq, k, rng, n_init=5) for k in range(1, 4)]; b = np.array([g["bic"] for g in G]); kh = int(np.argmin(b)) + 1
        mflag = bool(kh >= 2 and (b[0] - b.min()) > np.percentile(nul[i], 95)); multi[int(q)] = mflag
        if mflag:
            lab = A.gmm_predict(G[kh - 1], Xq); wq = ww[uu == q]
            if len(np.unique(wq)) > 1: amis.append(A.ami(lab, wq, rng, 50))
    flags = np.array([multi[int(q)] for q in ok_units])
    res["multi_pattern_n"] = int(flags.sum()); res["multi_pattern_by_cohort"] = {c: f"{int(flags[M['coh'][ok_units] == c].sum())}/{int(np.sum(M['coh'][ok_units] == c))}" for c in np.unique(M["coh"][ok_units])}
    res["ami_cluster_vs_walk_median"] = round(float(np.median(amis)), 3) if amis else None
    Ms = {k: v[ok_units] for k, v in M.items()}; res["clinical"] = A.clinical(flags.astype(float), Ms, rng, False)
    print(label, "multi", res["multi_pattern_n"], "/", len(ok_units), res["multi_pattern_by_cohort"], "AMI walk", res["ami_cluster_vs_walk_median"], flush=True)
    return res


COLORS = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2"]


def svg_curves(path, title, raw_curves, names, lab, k):
    """raw_curves: dict pair -> (n, 3, NPT). Grid rows = pairs, cols = channels; one line per cluster."""
    W, H, pw, ph, ml, mt = 760, 0, 220, 110, 70, 60; H = mt + len(names) * (ph + 40) + 40
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="11">',
         f'<rect width="{W}" height="{H}" fill="white"/><text x="10" y="20" font-size="14">{title}</text>']
    for c in range(k):
        s.append(f'<rect x="{10 + c * 150}" y="32" width="12" height="12" fill="{COLORS[c]}"/><text x="{26 + c * 150}" y="42">cluster {c} (n={int(np.sum(lab == c))})</text>')
    for r, nm in enumerate(names):
        for j, ch in enumerate(CH):
            x0, y0 = ml + j * (pw + 20), mt + r * (ph + 40); D = raw_curves[nm][:, j]
            means = [D[lab == c].mean(0) for c in range(k) if np.any(lab == c)]; lo, hi = min(m.min() for m in means), max(m.max() for m in means)
            pad = 0.1 * (hi - lo + 1e-6); lo, hi = lo - pad, hi + pad
            s.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#999"/>')
            s.append(f'<text x="{x0}" y="{y0 - 4}">{nm} · {ch}</text><text x="{x0 - 4}" y="{y0 + 8}" text-anchor="end">{hi:.2f}</text><text x="{x0 - 4}" y="{y0 + ph}" text-anchor="end">{lo:.2f}</text>')
            for c in range(k):
                if not np.any(lab == c): continue
                m = D[lab == c].mean(0); pts = " ".join(f"{x0 + pw * i / (NPT - 1):.1f},{y0 + ph * (hi - v) / (hi - lo):.1f}" for i, v in enumerate(m))
                s.append(f'<polyline points="{pts}" fill="none" stroke="{COLORS[c]}" stroke-width="1.6"/>')
            if r == len(names) - 1: s.append(f'<text x="{x0}" y="{y0 + ph + 14}">0%</text><text x="{x0 + pw}" y="{y0 + ph + 14}" text-anchor="end">100% stride (heel strike = 0)</text>')
    s.append("</svg>"); open(path, "w").write("\n".join(s))


def main(units_p, strides_p, outp):
    t0 = time.time(); D = dict(np.load(units_p, allow_pickle=False)); meta = json.loads(str(D["meta"])); S = dict(np.load(strides_p))
    n = len(meta); nL = np.bincount(S["uL"], minlength=n); keep = np.where(nL >= 3)[0]
    Mall = {"coh": np.array([m["cohort"] for m in meta]), "grp": np.array([m["group"] for m in meta]), "med": np.array([m["med"] for m in meta]),
            "person": np.array([f'{m["cohort"]}|{m["subject"]}' for m in meta]), "updrs": np.array([m["updrs"] for m in meta], float),
            "speed": np.array([m["speed"] for m in meta]), "cadence": np.array([m["cadence"] for m in meta]), "n_win": np.array([m["n_win"] for m in meta])}
    M = {k: v[keep] for k, v in Mall.items()}; rng = np.random.default_rng(0)
    res = {"n_units_total": n, "n_units_used": int(len(keep)), "excluded_fewer_than_3_strides": {c: int(np.sum((nL < 3) & (Mall["coh"] == c))) for c in np.unique(Mall["coh"])},
           "strides_per_unit_median": int(np.median(nL[keep])), "sets": {}}
    UC = unit_curves(S, n); UC = {k: v[keep] for k, v in UC.items()}
    figdir = os.path.join(os.path.dirname(outp), "figs_timeseries"); os.makedirs(figdir, exist_ok=True); labs_all = {}
    with Pool(4) as pool:
        for sname, pairs in SETS.items():
            blocks = [(p, ch) for p in pairs for ch in CH]
            Y = np.concatenate([UC[p][:, j] / UC[p][:, j].std() for p in pairs for j in range(3)], 1)
            res["sets"][sname] = {}
            for v in ("V0", "V1", "V2"):
                Yv = adjust_curves(Y, M["speed"], M["cadence"], M["coh"], v)
                res["sets"][sname][v], lab = run_set(Yv, blocks, M, rng, pool, f"{sname} {v}"); labs_all[(sname, v)] = lab
                if v in ("V0", "V2"):
                    svg_curves(os.path.join(figdir, f"{sname}_{v}.svg"), f"{sname} {v}: cluster mean curves (raw ERP, {KO[sname]})", UC, pairs, lab, int(lab.max()) + 1)
        mean_sets = [s for s in SETS if res["sets"][s]["V2"]["meaningful"]]; res["meaningful_sets_V2"] = mean_sets
        clin = {}
        for s in (mean_sets or list(SETS)):
            vv = "V2" if s in mean_sets else "V0"; clin[s] = {"version": vv, **A.clinical(labs_all[(s, vv)].astype(float), M, rng, True)}
        ps = [clin[s][k]["p"] for s in clin for k in ("C1_updrs", "C2_dne_dx", "C3_med", "C4_freezing")]; h = A.holm(ps); i = 0
        for s in clin:
            for k in ("C1_updrs", "C2_dne_dx", "C3_med", "C4_freezing"): clin[s][k]["holm_all"] = round(h[i], 4); i += 1
        res["clinical"] = clin; res["clinical_note"] = "V2 if meaningful, otherwise V0 clusters (exploratory, speed/cohort not removed)"
        ok = np.where(nL >= 10)[0]; hk = [PAIRS_L.index(("L_hip", "L_knee")), PAIRS_L.index(("L_knee", "L_ankle"))]
        allp = [PAIRS_L.index(p) for p in [("L_hip", "L_knee"), ("L_knee", "L_ankle"), ("L_hip", "R_hip"), ("L_arm", "R_arm"), ("R_arm", "L_hip"), ("thorax_yaw", "pelvis_yaw")]]
        res["within_person"] = {"chain_hip_knee_ankle": within_person(S, lambda C: C[:, hk].reshape(len(C), -1), ok, Mall, rng, pool, "within hka"),
                                "all_pairs": within_person(S, lambda C: C[:, allp].reshape(len(C), -1), ok, Mall, rng, pool, "within all")}
    json.dump(res, open(outp, "w"), indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("meaningful V2:", res["meaningful_sets_V2"], "done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main(*sys.argv[1:4])
