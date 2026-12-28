"""E5: does the coordination score (ERP) flag real unknowns that amplitude/speed scores miss?
Usage: python -I two_axis.py <features.npz> <out.json>"""
import sys, json, numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
F = np.load(sys.argv[1]); coh, upd, oth, subj = F["cohort"], F["updrs"], F["other"], F["subject"]
sid = np.array([f"{c}:{s}" for c, s in zip(coh, subj)]); spd = F["SPD"][:, 0]
FAM = {"ERP": F["ERP"], "KINSPD": np.hstack([F["KIN"], F["SPD"]]), "SPD": F["SPD"]}
S = {"DNE_PD": (coh == "DNE") & (oth == "healthy-control"), "DNE_other": (coh == "DNE") & (oth == "healthy-control"),
     "PDGaM_2plus": (coh == "PD-GaM") & (upd == "0")}
O = {"DNE_PD": (coh == "DNE") & (oth == "parkinson"), "DNE_other": (coh == "DNE") & (oth == "other-diseases"),
     "PDGaM_2plus": (coh == "PD-GaM") & np.isin(upd, ["2", "3"])}
def det(Xtr):
    mu, sd = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0) + 1e-9; lw = LedoitWolf().fit(np.nan_to_num((Xtr - mu) / sd))
    return lambda Y: lw.mahalanobis(np.nan_to_num((Y - mu) / sd))
A = lambda a, b: roc_auc_score(np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[a, b])
res = {}; rng = np.random.default_rng(0)
for nm in S:
    ref, ood = S[nm], O[nm]; acc = {k: [] for k in ["ERP", "KINSPD", "SPD", "ERP+KINSPD", "ERP+SPD", "erp_only_share", "kin_only_share", "both_share", "spearman_erp_kin_ood", "erp_flag_rate", "kin_flag_rate"]}
    for _ in range(20):
        u = np.unique(sid[ref]); tr = set(rng.permutation(u)[: int(.7 * len(u))])
        trm = ref & np.isin(sid, list(tr)); tem = ref & ~np.isin(sid, list(tr)); om = ood & ~np.isin(sid, list(tr))
        sc = {}
        for k, X in FAM.items():
            f = det(X[trm]); sc[k] = (f(X[tem]), f(X[om])); acc[k].append(A(*sc[k]))
        def rank(k):  # rank of score relative to held-out reference distribution (ECDF)
            si, so = sc[k]; ref_sorted = np.sort(si)
            return np.searchsorted(ref_sorted, si) / len(si), np.searchsorted(ref_sorted, so) / len(si)
        for comb in [("ERP", "KINSPD"), ("ERP", "SPD")]:
            r = [rank(k) for k in comb]; acc["+".join(comb)].append(A(np.mean([x[0] for x in r], 0), np.mean([x[1] for x in r], 0)))
        thr = {k: np.quantile(sc[k][0], .95) for k in ["ERP", "KINSPD"]}
        fe, fk = sc["ERP"][1] > thr["ERP"], sc["KINSPD"][1] > thr["KINSPD"]; anyf = (fe | fk).sum() or 1
        acc["erp_only_share"].append((fe & ~fk).sum() / anyf); acc["kin_only_share"].append((fk & ~fe).sum() / anyf)
        acc["both_share"].append((fe & fk).sum() / anyf); acc["erp_flag_rate"].append(fe.mean()); acc["kin_flag_rate"].append(fk.mean())
        ra, rb = np.argsort(np.argsort(sc["ERP"][1])), np.argsort(np.argsort(sc["KINSPD"][1])); acc["spearman_erp_kin_ood"].append(np.corrcoef(ra, rb)[0, 1])
    res[nm] = {k: [round(float(np.mean(v)), 3), round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)] for k, v in acc.items()}
    print(nm, res[nm])
json.dump(res, open(sys.argv[2], "w"), indent=1)
