"""E9: per-joint deep detectors (D1p, D4) -> validity on amplitude shifts, then timing (PLAN.md E9).
Usage: CAREPD_DIR=<dir> python -I deep_valid.py <erp_ood_deep_check.py> <out.json> [--dev]
--dev: 1 split, amplitude shifts only (lag blinded)."""
import os, sys, json
src = open(sys.argv[1]).read(); cut = src.index("# %% [markdown]\n# ## Part 1")
os.environ.setdefault("SMOKE", "0"); os.environ["EPOCH_MULT"] = "1"
G = {"__name__": "nb"}; exec(compile(src[:cut], sys.argv[1], "exec"), G)
np, torch, auc, to_X, to_net, perturb = G["np"], G["torch"], G["auc"], G["to_X"], G["to_net"], G["perturb"]
train_mae, WALKS, V, DEV, hand_feats, maha_fit = G["train_mae"], G["WALKS"], G["V"], G["DEV"], G["hand_feats"], G["maha_fit"]
from sklearn.decomposition import PCA
if os.environ.get("E9_MODEL") == "tf":                  # E10: transformer family, same scores renamed T*
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from tf_model import make_train
    train_mae = make_train(DEV, G["batches"], V)
DEVMODE = "--dev" in sys.argv; NS = 1 if DEVMODE else int(os.environ.get("E9_SPLITS", "3"))
SHIFTS = [("amp", 0.6), ("amp", 0.3)] + ([] if DEVMODE else [("lag", 45), ("lag", 90)])
rngp = np.random.default_rng(7); PARTS = [np.array_split(rngp.permutation(V), 4) for _ in range(2)]


@torch.no_grad()
def joint_err_and_feat(m, Xn):
    """per-joint log error (N,V) from the 8 partition masks, and per-joint features (N, V*128) from the unmasked encoder."""
    X = torch.tensor(Xn); E, Fe = [], []
    for i in range(0, len(X), 64):
        x = X[i:i + 64].to(DEV); n = len(x); err = torch.zeros(n, V, device=DEV); cnt = torch.zeros(V, device=DEV)
        for part in PARTS:
            for g in part:
                mk = torch.zeros(1, 1, 1, V, device=DEV); mk[..., g] = 1; mk = mk.expand(n, -1, -1, -1)
                r = ((m(x, mk) - x) ** 2).mean((1, 2))            # (n, V)
                err[:, g] += r[:, g]; cnt[g] += 1
        E.append(torch.log(err / cnt + 1e-12).cpu().numpy())
        h = m.enc(torch.cat([x, torch.zeros(n, 1, x.shape[2], V, device=DEV)], 1), pool=False)   # (n,64,T,V)
        Fe.append(torch.cat([h.mean(2), h.std(2)], 1).permute(0, 2, 1).reshape(n, -1).cpu().numpy())
    return np.concatenate(E), np.concatenate(Fe)


def fit(trw):
    subs = np.array([r["subject"] for _, r in trw]); us = np.unique(subs)
    cal = set(np.random.default_rng(3).permutation(us)[: max(2, int(round(.25 * len(us))))]); cm = np.isin(subs, list(cal))
    Xf = to_net(to_X([P for (P, _), c in zip(trw, cm) if not c])); Xc = to_net(to_X([P for (P, _), c in zip(trw, cm) if c]))
    m = train_mae(Xf, 0, 60); Ec, Fc = joint_err_and_feat(m, Xc)
    f1 = maha_fit(Ec); pca = PCA(min(20, len(Fc) - 1)).fit(Fc); f4 = maha_fit(pca.transform(Fc))
    rz = lambda A, med, mad: np.abs(A - med) / mad
    e_med = np.median(Ec, 0); e_mad = np.median(np.abs(Ec - e_med), 0) + 1e-9
    Fc3 = Fc.reshape(len(Fc), V, -1); f_mu, f_sd = Fc3.mean(0), Fc3.std(0) + 1e-6
    pj = lambda F3: (((F3 - f_mu) / f_sd) ** 2).mean(2)            # (N, V)
    pc = np.log(pj(Fc3)); p_med = np.median(pc, 0); p_mad = np.median(np.abs(pc - p_med), 0) + 1e-9
    def score(Xn):
        E, F = joint_err_and_feat(m, Xn); F3 = F.reshape(len(F), V, -1)
        return {"D1p": f1(E), "D4": f4(pca.transform(F)), "D1max": rz(E, e_med, e_mad).max(1),
                "D4max": ((np.log(pj(F3)) - p_med) / p_mad).max(1)}
    return score


REF_ALL = set(os.environ.get("E11_REF_ALL", "").split(",")) - {""}
def is_ref(c, r):
    if c in REF_ALL: return True
    if c in ("PD-GaM", "BMCLab", "T-SDU-PD", "3DGait"): return r["updrs"] is not None and int(r["updrs"]) == 0
    return str(r["other"]) == "healthy-control"


def load_elc(d):
    """E-LC straight segments already cut by meaning_datasets/scripts/elc_straight.py (project's own files)."""
    recs = json.load(open(os.path.join(d, "records.json"))); key = {f'{r["subject"]}/{r["walk"]}': r for r in recs}
    z = np.load(os.path.join(d, "joints_E-LC.npz"), allow_pickle=True); out = []
    for P, i in zip(z["joints"], z["ids"]):
        r = key.get(str(i))
        if r is None or not r.get("cadence") or not np.isfinite(r["cadence"]) or r["cadence"] <= 0: continue
        r = dict(r); r.setdefault("updrs", None); r.setdefault("other", None); out.append((np.asarray(P, np.float32), r))
    print("E-LC", len(out), "walks", flush=True); return out


for c in os.environ.get("E9_COHORTS", "DNE,PD-GaM").split(","):
    if c not in WALKS:
        WALKS[c] = load_elc(os.environ["ELC_DIR"]) if c == "E-LC" else G["load_cohort"](c)


res = {"dev": DEVMODE, "controlled": {}, "patients": {}}
COHORTS = os.environ.get("E9_COHORTS", "DNE,PD-GaM").split(",")
for c in COHORTS:
    ref = [w for w in WALKS[c] if is_ref(c, w[1])]
    marg = int(np.ceil(max(2 * 60.0 / r["cadence"] * r["fps"] for _, r in ref) * 0.25)) + 1
    ref = [w for w in ref if len(w[0]) - 2 * marg >= 32]; sid = np.array([w[1]["subject"] for w in ref]); rng = np.random.default_rng(0); acc = {}
    crop = lambda P: P[marg:len(P) - marg]
    for sp in range(NS):
        us = np.unique(sid); tr = set(rng.permutation(us)[: int(.7 * len(us))]); trm = np.isin(sid, list(tr))
        trw = [(crop(P), r) for (P, r), m in zip(ref, trm) if m]; te = [w for w, m in zip(ref, trm) if not m]
        S = fit(trw); Xte = to_X([crop(P) for P, _ in te]); si = S(to_net(Xte))
        Xtr = to_X([P for P, _ in trw]); href, Htr = hand_feats(Xtr); fe = maha_fit(Htr["ERP"]); fk = maha_fit(Htr["KIN"])
        si["ERP"] = fe(hand_feats(Xte, href)[1]["ERP"]); si["KIN"] = fk(hand_feats(Xte, href)[1]["KIN"])
        for s in SHIFTS:
            Xs = to_X([perturb(P, r, *s, marg) for P, r in te]); so = S(to_net(Xs)); H = hand_feats(Xs, href)[1]
            so["ERP"], so["KIN"] = fe(H["ERP"]), fk(H["KIN"])
            for k in si: acc.setdefault(f"{s[0]}{s[1]}", {}).setdefault(k, []).append(auc(si[k], so[k]))
        print(c, sp, {s: {k: round(v[-1], 3) for k, v in d.items()} for s, d in acc.items()}, flush=True)
    res["controlled"][c] = {s: {k: [round(float(np.mean(v)), 3), round(float(np.min(v)), 3), round(float(np.max(v)), 3)] for k, v in d.items()} for s, d in acc.items()}

C = res["controlled"]
valid = {k: all(C[c]["amp0.3"][k][0] >= 0.75 for c in C) for k in ["D1p", "D4", "D1max", "D4max"]}
res["validity"] = valid
if not DEVMODE and os.environ.get("E11_NO_PATIENTS") != "1":
    verdict = {}
    for k, ok in valid.items():
        if not ok: verdict[k] = "not judged (failed validity)"; continue
        if k not in ("D4", "D1max", "D4max"): verdict[k] = "not judged (dropped in dev)"; continue
        lag = {c: C[c]["lag90"][k][0] for c in C}; gap = {c: C[c]["lag90"]["ERP"][0] - lag[c] for c in C}
        verdict[k] = ("deep misses timing" if all(lag[c] <= 0.65 and gap[c] >= 0.15 for c in C) else
                      "deep catches timing" if all(lag[c] >= 0.80 for c in C) else "partial")
    res["timing_verdict"] = verdict
    SET = {"DNE_PD": ("DNE", "parkinson"), "DNE_other": ("DNE", "other-diseases"), "PDGaM_2plus": ("PD-GaM", None)}
    for n, (c, grp) in SET.items():
        ref = [w for w in WALKS[c] if is_ref(c, w[1])]
        ood = [w for w in WALKS[c] if (str(w[1]["other"]) == grp if grp else (w[1]["updrs"] is not None and int(w[1]["updrs"]) >= 2))]
        sr, so_ = np.array([w[1]["subject"] for w in ref]), np.array([w[1]["subject"] for w in ood]); rng = np.random.default_rng(1); acc = {}
        for sp in range(2):
            us = np.unique(sr); tr = set(rng.permutation(us)[: int(.7 * len(us))]); trm = np.isin(sr, list(tr)); om = ~np.isin(so_, list(tr))
            trw = [w for w, m in zip(ref, trm) if m]; S = fit(trw)
            Xi = to_X([P for (P, _), m in zip(ref, trm) if not m]); Xo = to_X([P for (P, _), m in zip(ood, om) if m])
            si, so = S(to_net(Xi)), S(to_net(Xo)); href, Htr = hand_feats(to_X([P for P, _ in trw])); fe = maha_fit(Htr["ERP"])
            si["ERP"], so["ERP"] = fe(hand_feats(Xi, href)[1]["ERP"]), fe(hand_feats(Xo, href)[1]["ERP"])
            rk = lambda k: (np.searchsorted(np.sort(si[k]), si[k]) / len(si[k]), np.searchsorted(np.sort(si[k]), so[k]) / len(si[k]))
            for k in ["D1p", "D4", "D1max", "D4max"]:
                a, b = rk(k), rk("ERP"); si[f"{k}+ERP"], so[f"{k}+ERP"] = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            for k in si: acc.setdefault(k, []).append(auc(si[k], so[k]))
            print(n, sp, {k: round(v[-1], 3) for k, v in acc.items()}, flush=True)
        res["patients"][n] = {k: round(float(np.mean(v)), 3) for k, v in acc.items()}
print(json.dumps(res, indent=1)); json.dump(res, open(sys.argv[2], "w"), indent=1)
