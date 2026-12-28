"""Confirmation of the slowing direction (PLAN_G_confirm.md). Usage: python3 -I g_confirm.py out/units.npz out/strides.npz out/g_confirm.json"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import analysis as A
import angles as G
from ts_extract import PAIRS_L, NPT

NP = 2000
COLS = [PAIRS_L.index(p) for p in [("L_hip", "L_knee"), ("L_knee", "L_ankle"), ("L_hip", "R_hip"), ("L_arm", "R_arm"), ("R_arm", "L_hip"), ("thorax_yaw", "pelvis_yaw"), ("pelvis_yaw", "L_hip")]]
P = len(COLS) * 3 * NPT


def cos(a, b): return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def slopes(S, wsp):
    uL, wL = S["uL"], S["wL"]; B, U = [], []
    for u in np.unique(uL):
        m = uL == u; ws = [w for w in np.unique(wL[m]) if np.sum(m & (wL == w)) >= 3]
        if len(ws) < 2: continue
        v = wsp[ws]
        if v.max() - v.min() < 0.1: continue
        Yw = np.array([S["CL"][m & (wL == w)][:, COLS].reshape(-1, P).mean(0) for w in ws]); vc = v - v.mean()
        B.append(vc @ (Yw - Yw.mean(0)) / (vc @ vc) * 0.1); U.append(u)
    return np.array(B), np.array(U)


def unit_mean(S, u): return S["CL"][S["uL"] == u][:, COLS].reshape(-1, P).mean(0)


def main(up, sp, outp):
    S, M, n = G.load(up, sp); rng = np.random.default_rng(2020); wsp = G.walk_speeds(); B, U = slopes(S, wsp); coh = M["coh"][U]; res = {"n_units": int(len(U)), "by_cohort": {c: int(np.sum(coh == c)) for c in np.unique(coh)}}
    # H1
    d = np.isin(coh, ["PD-GaM", "T-SDU-PD"]); t = np.isin(coh, ["3DGait", "BMCLab"]); dirD = B[d].mean(0); obs = cos(dirD, B[t].mean(0))
    null = np.array([cos(dirD, (B[t] * rng.choice([-1.0, 1.0], t.sum())[:, None]).mean(0)) for _ in range(NP)])
    res["H1"] = {"n_discovery": int(d.sum()), "n_test": int(t.sum()), "cosine": round(obs, 3), "null95": round(float(np.percentile(null, 95)), 3), "p": float((1 + np.sum(null >= obs)) / (NP + 1))}
    # per test cohort, descriptive
    res["H1"]["by_test_cohort"] = {c: round(cos(dirD, B[coh == c].mean(0)), 3) for c in ("3DGait", "BMCLab")}
    print("H1", res["H1"], flush=True)
    # H2
    dirNB = B[coh != "BMCLab"].mean(0); nL = np.bincount(S["uL"], minlength=n); b = (M["coh"] == "BMCLab") & (nL >= 3)
    ppl = [q for q in np.unique(M["person"][b]) if {"on", "off"} <= set(M["med"][b & (M["person"] == q)])]
    on = np.array([np.where(b & (M["person"] == q) & (M["med"] == "on"))[0][0] for q in ppl]); off = np.array([np.where(b & (M["person"] == q) & (M["med"] == "off"))[0][0] for q in ppl])
    D = np.array([unit_mean(S, a) - unit_mean(S, c) for a, c in zip(on, off)]); dv = M["speed"][on] - M["speed"][off]; obs = cos(D.mean(0), dirNB)
    null = np.array([cos((D * rng.choice([-1.0, 1.0], len(D))[:, None]).mean(0), dirNB) for _ in range(NP)])
    pred = np.outer(dv / 0.1, dirNB); k = float(np.sum(D * pred) / np.sum(pred * pred))
    per_person = np.array([cos(D[i], dirNB) for i in range(len(D))])
    res["H2"] = {"n_people": len(ppl), "speed_change_mean": round(float(dv.mean()), 3), "speed_change_up": int(np.sum(dv > 0)), "cosine": round(obs, 3), "null95": round(float(np.percentile(null, 95)), 3),
                 "p": float((1 + np.sum(null >= obs)) / (NP + 1)), "people_with_positive_cosine": int(np.sum(per_person > 0)),
                 "corr_person_alignment_vs_speed_change": round(float(np.corrcoef(A.rank(per_person), A.rank(dv))[0, 1]), 3),
                 "explained_by_speed_change_linear": round(float(1 - np.sum((D.mean(0) - pred.mean(0)) ** 2) / np.sum(D.mean(0) ** 2)), 3),
                 "explained_fitted_scale": round(float(1 - np.sum((D.mean(0) - k * pred.mean(0)) ** 2) / np.sum(D.mean(0) ** 2)), 3), "fitted_scale": round(k, 2)}
    print("H2", res["H2"], flush=True)
    # H3
    dirA = B.mean(0); u = dirA / np.linalg.norm(dirA); keep = nL >= 3; res["H3"] = {}
    for name, gb in (("pd_vs_hc", "parkinson"), ("other_vs_hc", "other-diseases")):
        idx = np.where(keep & (M["coh"] == "DNE") & np.isin(M["grp"], [gb, "healthy-control"]))[0]; Y = np.array([unit_mean(S, x) for x in idx]); g = M["grp"][idx] == gb
        Yc = Y - Y.mean(0); R = Yc - np.outer(Yc @ u, u); r = {"n_first": int(g.sum()), "n_second": int((~g).sum())}
        diff = Yc[g].mean(0) - Yc[~g].mean(0); r["share_of_diff_sq_along_direction"] = round(float((diff @ u) ** 2 / (diff @ diff)), 3)
        r["direction_score_d"] = round(float(((Yc @ u)[g].mean() - (Yc @ u)[~g].mean()) / np.sqrt(((Yc @ u)[g].var(ddof=1) + (Yc @ u)[~g].var(ddof=1)) / 2)), 2)
        for ver, Z in (("before_removal", Yc), ("after_removal", R)):
            st = G.welch(Z, g); nul = np.array([G.maxmass(G.welch(Z, rng.permutation(g))) for _ in range(NP)]); cl = G.report_clusters(st, nul, G.cohend(Z, g))
            r[ver] = {"clusters_p_lt_0.2": cl, "min_p_fw": min([c["p_fw"] for c in cl], default=1.0)}
        G.heatmap(os.path.join(os.path.dirname(outp), "figs_angles", f"H3_{name}_after_removing_slowing_direction.svg"), f"H3 DNE {name} after removing the within-person slowing direction (Cohen d)",
                  G.cohend(R, g), [c for c in r["after_removal"]["clusters_p_lt_0.2"] if c["p_fw"] < 0.05], 1.2)
        res["H3"][name] = r; print("H3", name, {k: v for k, v in r.items() if k not in ("before_removal", "after_removal")}, "before", r["before_removal"]["min_p_fw"], "after", r["after_removal"]["min_p_fw"], r["after_removal"]["clusters_p_lt_0.2"][:3], flush=True)
    h = A.holm([res["H1"]["p"], res["H2"]["p"], res["H3"]["pd_vs_hc"]["after_removal"]["min_p_fw"]]); res["holm"] = {"H1": round(h[0], 4), "H2": round(h[1], 4), "H3_pd_vs_hc": round(h[2], 4)}
    # direction description for the paper: top regions of the mean slope effect
    eff = B.mean(0) / (B.std(0, ddof=1) + 1e-12); st = B.mean(0) / (B.std(0, ddof=1) / np.sqrt(len(B)) + 1e-12)
    E = eff.reshape(len(G.CURVES), NPT)
    res["direction_regions"] = sorted([{"pair": G.CURVES[ci][0], "channel": G.CURVES[ci][1], "cycle_pct": [2 * i0, 2 * i1], "mass": round(m, 1),
                                        "peak_effect": round(float(E[ci, i0:i1 + 1][np.argmax(np.abs(E[ci, i0:i1 + 1]))]), 2)} for ci, i0, i1, m in G.clusters(st)], key=lambda r: -r["mass"])[:8]
    json.dump(res, open(outp, "w"), indent=1, ensure_ascii=False); print("holm", res["holm"])


if __name__ == "__main__":
    main(*sys.argv[1:4])
