"""post hoc: which ERP components carry the site signature? (E1 with ERP sub-blocks)
Usage: python -I posthoc_subsets.py <features.npz>"""
import sys, numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.covariance import LedoitWolf
F = np.load(sys.argv[1]); coh, upd, subj = F["cohort"], F["updrs"], F["subject"]
sid = np.array([f"{c}:{s}" for c, s in zip(coh, subj)]); en = list(F["erp_names"]); E = F["ERP"]
blocks = {k: [i for i, n in enumerate(en) if n.endswith(k)] for k in [":cos", ":sin", ":plv", ":dr_sd"]}
blocks["phase(cos+sin)"] = blocks[":cos"] + blocks[":sin"]; blocks["phase+plv"] = blocks["phase(cos+sin)"] + blocks[":plv"]
care = np.isin(coh, ["3DGait", "BMCLab", "PD-GaM", "T-SDU-PD"]); rng = np.random.default_rng(0)
def run(X, A):
    ref = care & (coh == A) & (upd == "0"); path = care & (coh == A) & np.isin(upd, ["2", "3"]); site = care & (coh != A) & (upd == "0")
    P, S = [], []
    for _ in range(20):
        u = np.unique(sid[ref]); tr = set(rng.permutation(u)[: int(.7 * len(u))])
        trm = ref & np.isin(sid, list(tr)); tem = ref & ~np.isin(sid, list(tr)); pm = path & ~np.isin(sid, list(tr))
        mu, sd = X[trm].mean(0), X[trm].std(0) + 1e-9; lw = LedoitWolf().fit((X[trm] - mu) / sd)
        f = lambda Y: lw.mahalanobis((Y - mu) / sd); si = f(X[tem])
        a = lambda o: roc_auc_score(np.r_[np.zeros(len(si)), np.ones(len(o))], np.r_[si, o])
        P.append(a(f(X[pm]))); S.append(a(f(X[site])))
    return np.mean(P), np.mean(S)
for A in ["PD-GaM", "BMCLab", "T-SDU-PD"]:
    print(A, {k: tuple(round(v, 3) for v in run(E[:, c], A)) for k, c in blocks.items()})
# univariate site AUROC (PD-GaM-0 vs BMCLab-0) top features
a, b = care & (coh == "PD-GaM") & (upd == "0"), care & (coh == "BMCLab") & (upd == "0")
u = [(abs(roc_auc_score(np.r_[np.zeros(a.sum()), np.ones(b.sum())], np.r_[E[a, i], E[b, i]]) - .5) + .5, en[i]) for i in range(E.shape[1])]
print("top site features PD-GaM vs BMCLab", sorted(u, reverse=True)[:10])
