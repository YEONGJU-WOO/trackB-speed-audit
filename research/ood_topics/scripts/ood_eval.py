"""E1 (site vs pathology shift), E2 (DNE open-set), E3 (per-pair explanation) -- see PLAN.md.
Usage: python -I ood_eval.py <features.npz> <out.json>"""
import sys, json
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

F = np.load(sys.argv[1], allow_pickle=False)
coh, subj, upd, oth = F["cohort"], F["subject"], F["updrs"], F["other"]
sid = np.array([f"{c}:{s}" for c, s in zip(coh, subj)])
spd = F["SPD"][:, 0]
FAM = {"ERP": F["ERP"], "ERP_ALL": F["ERP_ALL"], "KIN": F["KIN"], "SPD": F["SPD"],
       "KIN+SPD": np.hstack([F["KIN"], F["SPD"]]), "ERP+SPD": np.hstack([F["ERP"], F["SPD"]])}
pairs12 = list(dict.fromkeys(n.split(":")[0] for n in F["erp_names"]))


class Det:
    def __init__(self, X, kind):
        self.mu, self.sd = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-9; Z = self.z(X); self.kind = kind
        if kind == "maha":
            lw = LedoitWolf().fit(Z); self.P = lw.precision_; self.m = lw.location_
        else:
            self.R = Z
    def z(self, X): return np.nan_to_num((X - self.mu) / self.sd)
    def score(self, X):
        Z = self.z(X)
        if self.kind == "maha":
            D = Z - self.m; return np.einsum("ij,jk,ik->i", D, self.P, D)
        d = (Z ** 2).sum(1)[:, None] + (self.R ** 2).sum(1)[None] - 2 * Z @ self.R.T
        return np.partition(d, 9, axis=1)[:, 9]


def auc(s_in, s_out):
    if len(s_in) < 5 or len(s_out) < 5: return np.nan
    return roc_auc_score(np.r_[np.zeros(len(s_in)), np.ones(len(s_out))], np.r_[s_in, s_out])


def strat_auc(s_in, sp_in, s_out, sp_out, edges):
    """AUROC within speed bins (edges from reference), averaged with weights = n_out in bin."""
    vals, ws = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        a = (sp_in >= lo) & (sp_in < hi); b = (sp_out >= lo) & (sp_out < hi)
        if a.sum() >= 5 and b.sum() >= 5: vals.append(auc(s_in[a], s_out[b])); ws.append(b.sum())
    return float(np.average(vals, weights=ws)) if vals else np.nan


def splits(units, n=20, frac=0.7, seed=0):
    rng = np.random.default_rng(seed); u = np.unique(units)
    for _ in range(n):
        p = rng.permutation(u); yield set(p[: int(round(frac * len(u)))])


res = {"E1": {}, "E2": {}, "E3": {}}
# ---------------- E1 -----------------------------------------------------------------
care = np.isin(coh, ["3DGait", "BMCLab", "PD-GaM", "T-SDU-PD"])
for A in ["PD-GaM", "BMCLab", "T-SDU-PD"]:
    ref = care & (coh == A) & (upd == "0"); path = care & (coh == A) & np.isin(upd, ["2", "3"])
    site = care & (coh != A) & (upd == "0")
    out = {}
    for fam, X in FAM.items():
        for kind in ["maha", "knn"]:
            rows = {"path": [], "site": [], "path_speedstrat": [], **{f"site_{c}": [] for c in np.unique(coh[site])}}
            for tr in splits(sid[ref]):
                trm = ref & np.isin(sid, list(tr)); tem = ref & ~np.isin(sid, list(tr))
                pm = path & ~np.isin(sid, list(tr))
                d = Det(X[trm], kind); si = d.score(X[tem])
                rows["path"].append(auc(si, d.score(X[pm])))
                rows["site"].append(auc(si, d.score(X[site])))
                for c in np.unique(coh[site]):
                    rows[f"site_{c}"].append(auc(si, d.score(X[site & (coh == c)])))
                edges = np.quantile(spd[trm], [0, 1 / 3, 2 / 3, 1]); edges[0] = -np.inf; edges[-1] = np.inf
                rows["path_speedstrat"].append(strat_auc(si, spd[tem], d.score(X[pm]), spd[pm], edges))
            out[f"{fam}/{kind}"] = {k: [float(np.nanmean(v)), float(np.nanstd(v))] for k, v in rows.items()}
    res["E1"][A] = {"n_ref": int(ref.sum()), "n_path": int(path.sum()), "n_site": int(site.sum()), "auroc": out}
    print("E1", A, {k: (round(v["path"][0], 3), round(v["site"][0], 3), round(v["path_speedstrat"][0], 3))
                    for k, v in out.items() if k.endswith("maha")}, flush=True)

# ---------------- E2 (DNE) -------------------------------------------------------------
dne = coh == "DNE"; hc = dne & (oth == "healthy-control")
groups = {"parkinson": dne & (oth == "parkinson"), "other-diseases": dne & (oth == "other-diseases")}
e2 = {}
for fam, X in FAM.items():
    for kind in ["maha", "knn"]:
        rows = {g: [] for g in groups}; rows.update({f"{g}_speedstrat": [] for g in groups})
        rows["subject_level"] = {g: [] for g in groups}
        for tr in splits(sid[hc], seed=1):
            trm = hc & np.isin(sid, list(tr)); tem = hc & ~np.isin(sid, list(tr))
            d = Det(X[trm], kind); si = d.score(X[tem])
            edges = np.quantile(spd[trm], [0, 1 / 3, 2 / 3, 1]); edges[0] = -np.inf; edges[-1] = np.inf
            for g, m in groups.items():
                so = d.score(X[m]); rows[g].append(auc(si, so))
                rows[f"{g}_speedstrat"].append(strat_auc(si, spd[tem], so, spd[m], edges))
                # subject level: mean score per subject
                ui = [si[sid[tem] == u].mean() for u in np.unique(sid[tem])]
                uo = [so[sid[m] == u].mean() for u in np.unique(sid[m])]
                rows["subject_level"][g].append(auc(np.array(ui), np.array(uo)))
        e2[f"{fam}/{kind}"] = {k: ([float(np.nanmean(v)), float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
                                   if not isinstance(v, dict) else {g: [float(np.nanmean(x)), float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))] for g, x in v.items()})
                               for k, v in rows.items()}
res["E2"]["auroc_vs_hc"] = e2
res["E2"]["n"] = {"hc": int(hc.sum()), **{g: int(m.sum()) for g, m in groups.items()},
                  "subjects": {g: int(len(np.unique(sid[m]))) for g, m in {"hc": hc, **groups}.items()}}
print("E2", {k: (round(v["parkinson"][0], 3), round(v["other-diseases"][0], 3), round(v["parkinson_speedstrat"][0], 3)) for k, v in e2.items() if k.endswith("maha")}, flush=True)

# ---------------- E2b/E3: per-pair OOD profile ----------------------------------------
E = F["ERP"]; en = list(F["erp_names"])
pcols = {p: [en.index(f"{p}:{k}") for k in ["plv", "cos", "sin", "dr_sd"]] for p in pairs12}


def profile(train_mask, X_eval):
    """per-pair Mahalanobis (4 dims each) against the reference."""
    return np.stack([Det(E[train_mask][:, c], "maha").score(X_eval[:, c]) for c in pcols.values()], 1)


# leave-one-subject-out over DNE disease walks: HC reference fit on all HC (no disease labels used),
# profile -> logistic PD vs other-diseases with subject-held-out CV
dis = groups["parkinson"] | groups["other-diseases"]
Pr = np.log1p(profile(hc, E[dis])); ylab = (oth[dis] == "parkinson").astype(int); sd_ = sid[dis]
spd_d = F["SPD"][dis]


def loso_bacc(Xf):
    pred = np.zeros(len(ylab)); us = np.unique(sd_)
    for u in us:
        te = sd_ == u; mu, s = Xf[~te].mean(0), Xf[~te].std(0) + 1e-9
        clf = LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced").fit((Xf[~te] - mu) / s, ylab[~te])
        pred[te] = clf.predict_proba((Xf[te] - mu) / s)[:, 1]
    # subject-level balanced accuracy
    uy = np.array([ylab[sd_ == u][0] for u in us]); up = np.array([pred[sd_ == u].mean() for u in us])
    bacc = 0.5 * (((up > .5) & (uy == 1)).sum() / (uy == 1).sum() + ((up <= .5) & (uy == 0)).sum() / (uy == 0).sum())
    return float(bacc), float(roc_auc_score(uy, up))


res["E2"]["pd_vs_other_from_profile"] = {"pair_profile": loso_bacc(Pr), "speed_cadence": loso_bacc(np.nan_to_num(spd_d)),
                                         "profile+speed": loso_bacc(np.hstack([Pr, np.nan_to_num(spd_d)])),
                                         "raw_ERP": loso_bacc(E[dis]), "raw_KIN": loso_bacc(F["KIN"][dis])}
print("E2b", res["E2"]["pd_vs_other_from_profile"], flush=True)

# E3: mean per-pair profile of each disease group, relative to held-out HC; stability over subject halves
e3 = {}
rng = np.random.default_rng(3)
for g, m in groups.items():
    stab = []; mean_prof = []
    for tr in splits(sid[hc], n=20, seed=4):
        trm = hc & np.isin(sid, list(tr)); tem = hc & ~np.isin(sid, list(tr))
        pi, po = profile(trm, E[tem]), profile(trm, E[m])
        z = (np.median(po, 0) - np.median(pi, 0)) / (np.median(np.abs(pi - np.median(pi, 0)), 0) + 1e-9)
        mean_prof.append(z)
        us = np.unique(sid[m]); half = set(rng.permutation(us)[: len(us) // 2]); hm = np.isin(sid[m], list(half))
        za = np.median(po[hm], 0); zb = np.median(po[~hm], 0)
        ra, rb = np.argsort(np.argsort(za)), np.argsort(np.argsort(zb)); stab.append(np.corrcoef(ra, rb)[0, 1])
    mp = np.mean(mean_prof, 0)
    e3[g] = {"pair_shift_robust_z": dict(sorted(zip(pairs12, mp.round(3).tolist()), key=lambda t: -t[1])),
             "split_half_rank_stability": [float(np.mean(stab)), float(np.percentile(stab, 2.5)), float(np.percentile(stab, 97.5))]}
res["E3"] = e3
print("E3", json.dumps(e3, indent=0)[:1500])
json.dump(res, open(sys.argv[2], "w"), indent=1)
