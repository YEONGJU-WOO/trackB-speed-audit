"""Train heads on C0 training features, apply to test walks under each condition; verdicts per PLAN.md."""
import sys, os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "deep")); sys.path.insert(0, os.path.join(HERE, "..", "..", "trackB_carepd"))
import carepd_deep as D, domain_shift as DS
from safe_pickle import safe_load
from smpl_fk import fk
import torch
from scipy.stats import spearmanr, rankdata
torch.set_num_threads(4); dev = torch.device("cpu")
W = D.load_walks(lambda c: os.path.join(DS.PK, f"{c}_canonical.pkl"), safe_load, fk)
S = DS.sample(W); y = np.array([w["y"] for w in S]); coh = np.array([w["cohort"] for w in S])
subj = np.array([w["cohort"] + "|" + w["subject"] for w in S]); test = np.array([w["split"] == "test" for w in S])
F0, wi0, tag0 = DS.feats(None, S, "C0") if os.path.exists(os.path.join(DS.OUT, "feat_C0.npz")) else (None,) * 3
views = D.MODEL_CFG["motionbert"]["views"]; heads = {}
for v in views:
    m = (tag0 == f"own:{v}") & ~test[wi0]
    hp, _ = D.best_params(DS.REPO, "motionbert", "BMCLab", v)
    heads[v] = D.train_head(F0[m][:, None].astype(np.float16), y[wi0[m]], hp, dev, 4)


def predict(F, wi, tag):
    lg = {}
    for v in views:
        lv = D.head_logits(heads[v], F[:, None], dev)
        for k in range(len(F)):
            if tag[k] in (f"own:{v}", "both"):
                lg.setdefault(wi[k], []).append(lv[k])
    return {i: float(D.softmax(np.mean(l, 0, keepdims=True))[0] @ np.arange(4)) for i, l in lg.items()}


def pooled_rho(p, idx):
    idx = [i for i in idx if i in p]; r_p, r_y = [], []
    for c in DS.NS:
        ii = [i for i in idx if coh[i] == c]
        if len(ii) > 2:
            r_p += list(rankdata([p[i] for i in ii]) / len(ii)); r_y += list(rankdata(y[ii]) / len(ii))
    return float(spearmanr(r_p, r_y)[0])


res = {}; P = {}
for c in ["C0", "C1", "C2", "C3", "C4"]:
    if not os.path.exists(os.path.join(DS.OUT, f"feat_{c}.npz")):
        continue
    F, wi, tag = DS.feats(None, S, c); m = test[wi]
    P[c] = predict(F[m], wi[m], tag[m])
    ti = sorted(P[c]); res[c] = {"n_walks": len(ti), "rho_pooled": pooled_rho(P[c], ti),
        "per_cohort": {k: (float(spearmanr([P[c][i] for i in ti if coh[i] == k], y[[i for i in ti if coh[i] == k]])[0])
                           if sum(coh[i] == k for i in ti) > 2 else None) for k in DS.NS},
        "pred_mean": float(np.mean([P[c][i] for i in ti])), "pred_sd": float(np.std([P[c][i] for i in ti]))}
rng = np.random.default_rng(0); tsub = sorted(set(subj[test]))
for c in ("C0", "C4"):
    if c in P:
        bs = []
        for _ in range(2000):
            pick = rng.choice(tsub, len(tsub)); idx = [i for s in pick for i in np.where(subj == s)[0] if i in P[c]]
            bs.append(pooled_rho(P[c], idx))
        res[c]["ci95"] = [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]
r0 = res["C0"]["rho_pooled"]
def verdict(r):
    share = r / r0 if r0 > 0 else float("nan")
    return ("removes" if (r <= 0.10 or share <= 1 / 3) else "keeps" if share >= 2 / 3 else "partly"), share
for c in res:
    res[c]["verdict"], res[c]["retained"] = verdict(res[c]["rho_pooled"]) if c != "C0" else ("reference", 1.0)
out = {"conditions": res}
if "C4" in res:
    out["input_differences_can_explain_site_x"] = res["C4"]["verdict"] == "removes"
if "C1" in res and "C3" in res:
    out["frame_rate_error_alone_can_explain"] = res["C1"]["verdict"] == "removes" and res["C3"]["verdict"] in ("keeps", "partly")
    out["phone_like_input_itself_removes"] = res["C3"]["verdict"] == "removes"
json.dump(out, open(os.path.join(HERE, "result_domain_shift.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
