"""Post-hoc checks (not pre-registered) for ts_analysis results: do the V0 clinical links and the within-person multi-pattern link
survive speed, cadence and stride-count control? Usage: python3 -I ts_posthoc.py out/units.npz out/strides.npz out/ts_posthoc.json"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from multiprocessing import Pool
import analysis as A
from ts_extract import PAIRS_L
from ts_analysis import SETS, CH, unit_curves, _null_scores, NNULL_P
from angles import load, resid

NPERM = 20000


def c1_resid(lab, y, coh, covs, rng, categorical=True):
    """Within-cohort UPDRS test after removing covs (within cohort) from UPDRS: cluster label (categorical) or 0/1 flag."""
    yr = resid(y[:, None], *covs, coh)[:, 0] if len(covs) == 2 else None
    if yr is None:
        yr = np.zeros_like(y)
        for c in np.unique(coh):
            m = coh == c; X = np.column_stack([np.ones(m.sum())] + [v[m] for v in covs]); yr[m] = y[m] - X @ np.linalg.lstsq(X, y[m], rcond=None)[0]
    def stat(l):
        t = 0
        for c in np.unique(coh):
            m = coh == c; r = A.rank(yr[m])
            t += sum((r[l[m] == g].mean() - r.mean()) ** 2 * (l[m] == g).sum() for g in np.unique(l[m])) / m.sum() ** 2
        return t
    obs = stat(lab); idx = {c: np.where(coh == c)[0] for c in np.unique(coh)}; perm = []
    for _ in range(NPERM):
        l = lab.copy()
        for c, ii in idx.items(): l[ii] = lab[rng.permutation(ii)]
        perm.append(stat(l))
    means = {str(g): round(float(yr[lab == g].mean()), 3) for g in np.unique(lab)}
    return {"p": float((1 + np.sum(np.array(perm) >= obs - 1e-12)) / (NPERM + 1)), "resid_updrs_mean_by_group": means}


def main(up, sp, outp):
    S, M, n = load(up, sp); rng = np.random.default_rng(11); nL = np.bincount(S["uL"], minlength=n); keep = np.where(nL >= 3)[0]
    UC = unit_curves(S, n); UC = {k: v[keep] for k, v in UC.items()}; Mk = {k: v[keep] for k, v in M.items()}; res = {"between_V0": {}}
    m = np.isin(Mk["coh"], A.UPDRS_COH) & np.isfinite(Mk["updrs"])
    for sname in ("arm_arm", "all_pairs", "chain_hip_knee_ankle", "arm_opp_hip"):
        pairs = SETS[sname]; Y = np.concatenate([UC[p][:, j] / UC[p][:, j].std() for p in pairs for j in range(3)], 1)
        mu, V, ev = A.pca(Y); X = (Y - mu) @ V.T; G, b = A.bic_path(X, rng); k = int(np.argmin(b)) + 1; lab = A.gmm_predict(G[k - 1], X)
        r = {"k": k, "sizes": [int(np.sum(lab == c)) for c in range(k)], "speed_by_cluster": [round(float(Mk["speed"][lab == c].mean()), 3) for c in range(k)]}
        r["C1_updrs_raw"] = c1_resid(lab[m], Mk["updrs"][m], Mk["coh"][m], [], rng)
        r["C1_updrs_after_speed_cadence"] = c1_resid(lab[m], Mk["updrs"][m], Mk["coh"][m], [Mk["speed"][m], Mk["cadence"][m]], rng)
        d = Mk["coh"] == "DNE"; g = Mk["grp"][d]; ld = lab[d]; sp_ = Mk["speed"][d]; cad = Mk["cadence"][d]
        # DNE dx after speed: within each speed tertile, chi2 of dx x cluster, summed; permute dx within tertile
        tert = np.digitize(sp_, np.percentile(sp_, [33.3, 66.7]))
        def chi(gg):
            t = 0
            for q in range(3):
                mm = tert == q
                if mm.sum() < 3: continue
                T = np.array([[np.sum((gg[mm] == a) & (ld[mm] == c)) for c in np.unique(ld)] for a in np.unique(g)], float); E = np.outer(T.sum(1), T.sum(0)) / max(T.sum(), 1)
                t += float(((T - E) ** 2 / np.maximum(E, 1e-9)).sum())
            return t
        obs = chi(g); perm = []
        for _ in range(5000):
            gg = g.copy()
            for q in range(3): ii = np.where(tert == q)[0]; gg[ii] = g[rng.permutation(ii)]
            perm.append(chi(gg))
        r["C2_dne_dx_within_speed_tertiles_p"] = float((1 + np.sum(np.array(perm) >= obs - 1e-12)) / 5001)
        r["dne_table"] = {a: [int(np.sum((g == a) & (ld == c))) for c in range(k)] for a in np.unique(g)}
        res["between_V0"][sname] = r; print(sname, r, flush=True)
    # within-person multi-pattern flag (all_pairs and hka), recomputed
    ok = np.where(nL >= 10)[0]; allp = [PAIRS_L.index(p) for p in [("L_hip", "L_knee"), ("L_knee", "L_ankle"), ("L_hip", "R_hip"), ("L_arm", "R_arm"), ("R_arm", "L_hip"), ("thorax_yaw", "pelvis_yaw")]]
    hk = allp[:2]; res["within"] = {}
    with Pool(4) as pool:
        for nm, cols in (("all_pairs", allp), ("chain_hip_knee_ankle", hk)):
            sel = np.isin(S["uL"], ok); Y = S["CL"][sel][:, cols].reshape(sel.sum(), -1); uu = S["uL"][sel]; Y = Y / Y.std(0).mean(); mu, V, ev = A.pca(Y); X = (Y - mu) @ V[:3].T
            nul = np.array(pool.map(_null_scores, [(X[uu == q], 7000 + int(q) * 100 + i, 3, 5) for q in ok for i in range(NNULL_P)])).reshape(len(ok), NNULL_P)
            flag = np.zeros(len(ok), int); dB = np.zeros(len(ok))
            for i, q in enumerate(ok):
                Xq = X[uu == q]; b = np.array([A.gmm_fit(Xq, k, rng, n_init=5)["bic"] for k in range(1, 4)]); dB[i] = b[0] - b.min()
                flag[i] = int(np.argmin(b) >= 1 and dB[i] > np.percentile(nul[i], 95))
            coh = M["coh"][ok]; ns = nL[ok].astype(float); spd = M["speed"][ok]; cad = M["cadence"][ok]
            def wrho(a, bb):
                t = 0; N = 0
                for c in np.unique(coh):
                    mm = coh == c
                    if mm.sum() < 5 or np.std(a[mm]) == 0: continue
                    t += np.corrcoef(A.rank(a[mm]), A.rank(bb[mm]))[0, 1] * mm.sum(); N += mm.sum()
                return round(float(t / N), 3)
            r = {"n_multi": int(flag.sum()), "within_cohort_rho_flag_vs_nstrides": wrho(flag.astype(float), ns), "within_cohort_rho_flag_vs_speed": wrho(flag.astype(float), spd),
                 "within_cohort_rho_dBIC_vs_nstrides": wrho(dB, ns)}
            mu_ = np.isin(coh, A.UPDRS_COH) & np.isfinite(M["updrs"][ok])
            r["C1_updrs_after_speed_cadence"] = c1_resid(flag[mu_], M["updrs"][ok][mu_], coh[mu_], [spd[mu_], cad[mu_]], rng)
            r["C1_updrs_after_speed_cadence_logstrides"] = c1_resid(flag[mu_], M["updrs"][ok][mu_], coh[mu_], [spd[mu_], cad[mu_], np.log(ns[mu_])], rng)
            res["within"][nm] = r; print(nm, r, flush=True)
    json.dump(res, open(outp, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main(*sys.argv[1:4])
