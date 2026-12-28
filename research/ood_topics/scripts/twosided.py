"""E8: one- vs two-sided reconstruction / SVDD scores (PLAN.md E8). Reuses the notebook code (data loading, shifts, models).
Usage: CAREPD_DIR=<dir with *_canonical.pkl> python -I twosided.py <erp_ood_deep_check.py> <out.json>"""
import os, sys, json
src = open(sys.argv[1]).read()
cut = src.index("# %% [markdown]\n# ## Part 1")
os.environ.setdefault("SMOKE", "0"); os.environ["EPOCH_MULT"] = "1"
G = {"__name__": "nb"}; exec(compile(src[:cut], sys.argv[1], "exec"), G)
np, auc, to_X, to_net, perturb = G["np"], G["auc"], G["to_X"], G["to_net"], G["perturb"]
train_mae, score_mae, train_svdd, WALKS = G["train_mae"], G["score_mae"], G["train_svdd"], G["WALKS"]
EP = {"mae": 60, "svdd": 40}; NS = int(os.environ.get("E8_SPLITS", "2"))


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b)); return float(np.corrcoef(ra, rb)[0, 1])


def fit_scores(trw_seqs, rng):
    """fit D1/D2 on 80% of training subjects' walks, calibrate on the other 20%. returns scorer(X)->{name: score}"""
    subs = np.array([r["subject"] for _, r in trw_seqs]); us = np.unique(subs)
    cal = set(rng.permutation(us)[: max(1, int(.2 * len(us)))]); cm = np.isin(subs, list(cal))
    Xf = to_net(to_X([P for (P, _), m in zip(trw_seqs, cm) if not m])); Xc = to_net(to_X([P for (P, _), m in zip(trw_seqs, cm) if m]))
    mae = train_mae(Xf, 0, EP["mae"]); sv = train_svdd(Xf, 0, EP["svdd"])
    raw = lambda Xn: {"D1": np.log(score_mae(mae, Xn) + 1e-12), "D2": np.log(sv(Xn) + 1e-12)}
    c = raw(Xc); med = {k: np.median(v) for k, v in c.items()}; mad = {k: np.median(np.abs(v - med[k])) + 1e-9 for k, v in c.items()}
    def score(Xn):
        r = raw(Xn); out = {}
        for k, v in r.items(): out[f"{k}_one"] = v; out[f"{k}_two"] = np.abs(v - med[k]) / mad[k]
        return out
    return score


def is_ref(c, r): return (r["updrs"] is not None and int(r["updrs"]) == 0) if c == "PD-GaM" else str(r["other"]) == "healthy-control"


res = {"controlled": {}, "patients": {}}
for c in ["DNE", "PD-GaM"]:
    ref = [w for w in WALKS[c] if is_ref(c, w[1])]
    marg = int(np.ceil(max(2 * 60.0 / r["cadence"] * r["fps"] for _, r in ref) * 0.25)) + 1
    ref = [w for w in ref if len(w[0]) - 2 * marg >= 32]; sid = np.array([w[1]["subject"] for w in ref]); rng = np.random.default_rng(0); acc = {}
    for sp in range(NS):
        us = np.unique(sid); tr = set(rng.permutation(us)[: int(.7 * len(us))]); trm = np.isin(sid, list(tr))
        crop = lambda P: P[marg:len(P) - marg]
        trw = [(crop(P), r) for (P, r), m in zip(ref, trm) if m]; te = [w for w, m in zip(ref, trm) if not m]
        S = fit_scores(trw, np.random.default_rng(10 + sp)); si = S(to_net(to_X([crop(P) for P, _ in te])))
        for s in [("lag", 90), ("amp", 0.6), ("amp", 0.3)]:
            so = S(to_net(to_X([perturb(P, r, *s, marg) for P, r in te])))
            for k in si: acc.setdefault(f"{s[0]}{s[1]}", {}).setdefault(k, []).append(auc(si[k], so[k]))
        print(c, sp, {s: {k: round(v[-1], 3) for k, v in d.items()} for s, d in acc.items()}, flush=True)
    res["controlled"][c] = {s: {k: round(float(np.mean(v)), 3) for k, v in d.items()} for s, d in acc.items()}

SET = {"DNE_PD": ("DNE", "parkinson"), "DNE_other": ("DNE", "other-diseases"), "PDGaM_2plus": ("PD-GaM", None)}
for n, (c, grp) in SET.items():
    ref = [w for w in WALKS[c] if is_ref(c, w[1])]
    ood = [w for w in WALKS[c] if (str(w[1]["other"]) == grp if grp else (w[1]["updrs"] is not None and int(w[1]["updrs"]) >= 2))]
    sr, so_ = np.array([w[1]["subject"] for w in ref]), np.array([w[1]["subject"] for w in ood]); rng = np.random.default_rng(1); acc = {}; rho = []
    for sp in range(NS):
        us = np.unique(sr); tr = set(rng.permutation(us)[: int(.7 * len(us))]); trm = np.isin(sr, list(tr)); om = ~np.isin(so_, list(tr))
        S = fit_scores([w for w, m in zip(ref, trm) if m], np.random.default_rng(20 + sp))
        si = S(to_net(to_X([P for (P, _), m in zip(ref, trm) if not m]))); oo = [w for w, m in zip(ood, om) if m]; so = S(to_net(to_X([P for P, _ in oo])))
        for k in si: acc.setdefault(k, []).append(auc(si[k], so[k]))
        arm = np.array([w[1]["arm_swing_min"] for w in oo]); rho.append(spearman(arm, so["D1_one"]))
        print(n, sp, {k: round(v[-1], 3) for k, v in acc.items()}, "rho(arm swing, D1 one)", round(rho[-1], 3), flush=True)
    res["patients"][n] = {**{k: round(float(np.mean(v)), 3) for k, v in acc.items()}, "spearman_armswing_D1one": round(float(np.mean(rho)), 3)}

C = res["controlled"]; P = res["patients"]
res["verdict"] = {
    "H1": all(C[c]["amp0.3"]["D1_one"] < 0.45 and C[c]["amp0.3"]["D1_two"] >= 0.60 for c in C),
    "H2a": all(P[n]["spearman_armswing_D1one"] > 0.10 for n in ["DNE_PD", "PDGaM_2plus"]),
    "H2b_settings": [n for n in P if P[n]["D1_two"] - P[n]["D1_one"] >= 0.02]}
res["verdict"]["H2b"] = len(res["verdict"]["H2b_settings"]) >= 2
print(json.dumps(res, indent=1)); json.dump(res, open(sys.argv[2], "w"), indent=1)
