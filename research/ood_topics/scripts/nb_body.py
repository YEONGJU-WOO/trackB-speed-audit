# %% [markdown]
# # ERP x OOD: do deep detectors miss timing-only shifts? (Kaggle GPU)
# Settings: Accelerator **GPU**, **Internet on**. Run all. For a quick code check first, change `SMOKE` to `True` in the next cell.
#
# Data: public CARE-PD (Hugging Face `vida-adl/CARE-PD`, PD-GaM and DNE files, about 100 MB). No sign-up.
#
# What it tests (criteria written before any run, also in research/ood_topics/PLAN.md, E6):
# - Shifts on held-out reference walks: left-arm chain delayed by 45 or 90 degrees of a stride (timing only), or left-arm motion scaled by 0.6 or 0.3 (amplitude only).
# - Detectors: ERP / KIN / SPD Mahalanobis (as in the CPU runs), D1 ST-GCN masked-joint autoencoder, D2 Deep SVDD, D3 supervised ST-GCN (MSP, energy, feature Mahalanobis).
# - Validity: some deep detector >= 0.75 AUROC on amp-0.3 in both sets.
# - C1: ERP lag-90 AUROC beats the best deep detector by >= 0.10 in both sets (fails if within 0.03 in both).
# - C2: on real patients, rank-average(ERP, best one-class deep) beats that deep score by >= 0.02 in >= 2 of 3 settings.
# - C3: for flagged perturbed walks, the higher of the ERP and KIN percentiles names the shift type in >= 80% of lag-90 and amp-0.3 walks.
#
# Output: `/kaggle/working/erp_ood_deep_check.json` and a printed verdict table.

# %%
import os, json, time, pickle, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fnn
from numpy.lib.stride_tricks import sliding_window_view
from scipy.interpolate import interp1d
from scipy.signal import hilbert, savgol_filter
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
# ---- edit these three if needed ----
SMOKE = os.environ.get("SMOKE", "0") == "1"     # True: tiny run to check the code (a few minutes)
EPOCH_MULT = float(os.environ.get("EPOCH_MULT", "2"))   # 2 = the pre-registered rerun (1x failed the validity check on CPU)
N_SPLITS_FULL = int(os.environ.get("N_SPLITS", "5"))
LOCAL_PKL = os.environ.get("CAREPD_DIR")    # optional: folder with *_canonical.pkl instead of downloading
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
DEV = "cuda" if torch.cuda.is_available() else "cpu"
N_SPLITS = 1 if SMOKE else N_SPLITS_FULL
T_LEN = 128
print("device", DEV, "smoke", SMOKE)

# %% [markdown]
# ## Project code, inlined (safe pickle loader, forward kinematics, gait concepts, ERP)

# %%
#<<INLINE>>

# %% [markdown]
# ## Load CARE-PD (PD-GaM, DNE) and rebuild walks

# %%
def pkl_path(c):
    if LOCAL_PKL: return os.path.join(LOCAL_PKL, f"{c}_canonical.pkl")
    from huggingface_hub import hf_hub_download
    return hf_hub_download("vida-adl/CARE-PD", f"Canonicalized_SMPL_pickles/{c}_canonical.pkl", repo_type="dataset")


def load_cohort(c):
    data = safe_load(pkl_path(c)); out = []
    for sid, ws in data.items():
        for wid, w in ws.items():
            fps = float(w.get("fps") or 30); P = fk(np.asarray(w["pose"]), None if w.get("trans") is None else np.asarray(w["trans"]))
            try: r = concepts(P, fps)
            except Exception: continue
            r.update(cohort=c, subject=str(sid), walk=str(wid), updrs=w.get("UPDRS_GAIT"), other=w.get("other"), fps=fps)
            if not r.get("cadence") or not np.isfinite(r["cadence"]) or r["cadence"] <= 0: continue
            out.append((P.astype(np.float32), r))
    print(c, len(out), "walks", flush=True); return out


WALKS = {c: load_cohort(c) for c in ["PD-GaM", "DNE"]}
if SMOKE:
    rng0 = np.random.default_rng(0)
    for c in WALKS: WALKS[c] = [WALKS[c][i] for i in sorted(rng0.permutation(len(WALKS[c]))[:250])]

# %% [markdown]
# ## Shifts and hand-made features (same code path as the CPU runs E4/E5)

# %%
ARM, COLLAR = [16, 18, 20], 13
CFG = dict(T=T_LEN, hampel=3, sg=9)
PAIRS = ["bilat_thigh", "bilat_shank", "bilat_uarm", "intra_leg_L", "intra_leg_R", "intra_arm_L",
         "intra_arm_R", "pelvis_thorax", "contra_armL_legR", "contra_armR_legL", "trunk_seg", "head_trunk"]
CONCEPTS = {"bilat_thigh": ("1>4", "2>5"), "bilat_shank": ("4>7", "5>8"), "bilat_uarm": ("16>18", "17>19"),
            "intra_leg_L": ("1>4", "4>7"), "intra_leg_R": ("2>5", "5>8"), "intra_arm_L": ("16>18", "18>20"),
            "intra_arm_R": ("17>19", "19>21"), "trunk_seg": ("3>6", "6>9"), "pelvis_thorax": ("0>1", "9>13"),
            "contra_armL_legR": ("16>18", "2>5"), "contra_armR_legL": ("17>19", "1>4"), "head_trunk": ("12>15", "6>9")}
BONES = bones(KINEMATIC_TREE); BNAMES = [f"{a}>{b}" for a, b in BONES]


def perturb(P, r, kind, val, margin):
    stride = 2 * 60.0 / r["cadence"] * r["fps"]; Q = P.copy()
    rel = P[:, ARM] - P[:, [COLLAR]]
    if kind == "lag":
        Q[:, ARM] = P[:, [COLLAR]] + np.roll(rel, int(round(val / 360.0 * stride)), axis=0)
    elif kind == "amp":
        m = rel.mean(0, keepdims=True); Q[:, ARM] = P[:, [COLLAR]] + m + val * (rel - m)
    return Q[margin:len(P) - margin] if margin else Q


def to_X(seqs):
    """list of (T,24,3) -> (N,24,3,T_LEN)"""
    return np.stack([resample(np.asarray(P, np.float32).transpose(1, 2, 0), T_LEN) for P in seqs]).astype(np.float32)


def hand_feats(X, ref=None):
    sig, ref = segment_signals(X, BONES, ref)
    sig = hampel(sig, CFG["hampel"], 3.0); xs, v = smooth_and_diff(sig, CFG["sg"], 2)
    _, _, phi, rr = node_phase(xs, v, "erp")
    E = []
    for c in PAIRS:
        a, b = CONCEPTS[c]; i, j = BNAMES.index(a), BNAMES.index(b)
        d = phi[:, i] - phi[:, j]; cs, sn = np.cos(d).mean(-1), np.sin(d).mean(-1)
        E += [np.sqrt(cs ** 2 + sn ** 2), cs, sn, (rr[:, i] - rr[:, j]).std(-1)]
    a = X[:, [p for p, _ in BONES]]; b = X[:, [q for _, q in BONES]]; u = b - a
    u = u / (np.linalg.norm(u, axis=2, keepdims=True) + 1e-8)
    raw_sig, _ = segment_signals(X, BONES, ref)
    KIN = np.concatenate([raw_sig.std(-1), u.mean(-1).reshape(len(X), -1)], 1)
    return ref, {"ERP": np.stack(E, 1), "KIN": KIN}


def maha_fit(Xtr):
    mu, sd = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0) + 1e-9; lw = LedoitWolf().fit(np.nan_to_num((Xtr - mu) / sd))
    return lambda Y: lw.mahalanobis(np.nan_to_num((Y - mu) / sd))


def auc(si, so): return float(roc_auc_score(np.r_[np.zeros(len(si)), np.ones(len(so))], np.r_[si, so]))

# %% [markdown]
# ## ST-GCN backbone and the three deep detectors

# %%
V = 22   # body joints (hands dropped)
EDGES = [(j, PARENTS[j]) for j in range(1, V)]


def norm_adj():
    A = np.eye(V)
    for i, j in EDGES: A[i, j] = A[j, i] = 1
    d = A.sum(1); return torch.tensor(A / np.sqrt(np.outer(d, d)), dtype=torch.float32)


def to_net(X):
    """(N,24,3,T) joints -> (N,6,T,V) root-relative, leg-length scaled positions + velocities"""
    P = X[:, :V] - X[:, :1]
    leg = np.linalg.norm(X[:, 4] - X[:, 1], axis=1).mean(-1) + np.linalg.norm(X[:, 7] - X[:, 4], axis=1).mean(-1)
    P = P / leg[:, None, None, None]
    Vel = np.gradient(P, axis=-1) * 10
    return np.concatenate([P, Vel], 2).transpose(0, 2, 3, 1).astype(np.float32)


class Block(nn.Module):
    def __init__(s, ci, co, stride=1):
        super().__init__(); s.g = nn.Conv2d(ci, co, 1); s.t = nn.Conv2d(co, co, (9, 1), (stride, 1), (4, 0))
        s.n1, s.n2 = nn.BatchNorm2d(co), nn.BatchNorm2d(co)
        s.res = nn.Identity() if (ci == co and stride == 1) else nn.Conv2d(ci, co, 1, (stride, 1))
    def forward(s, x, A):
        h = torch.einsum("nctv,vw->nctw", s.g(x), A); h = Fnn.relu(s.n1(h)); h = s.n2(s.t(h))
        return Fnn.relu(h + s.res(x))


class STGCN(nn.Module):
    def __init__(s, ci=6, ch=(64, 64, 128), strides=(1, 2, 2)):
        super().__init__(); s.register_buffer("A", norm_adj()); s.bn = nn.BatchNorm1d(ci * V)
        c = [ci] + list(ch); s.blocks = nn.ModuleList([Block(c[i], c[i + 1], strides[i]) for i in range(len(ch))])
    def forward(s, x, pool=True):
        n, c, t, v = x.shape; x = s.bn(x.permute(0, 1, 3, 2).reshape(n, c * v, t)).reshape(n, c, v, t).permute(0, 1, 3, 2)
        for b in s.blocks: x = b(x, s.A)
        return x.mean((2, 3)) if pool else x


class MaskAE(nn.Module):
    """D1: hide a random 30% of joints (whole sequence), reconstruct every joint from the rest."""
    def __init__(s):
        super().__init__(); s.enc = STGCN(7, (64, 64, 64), (1, 1, 1)); s.dec = nn.Conv2d(64, 6, 1)
    def forward(s, x, m):   # m: (N,1,1,V) 1 = hidden
        return s.dec(s.enc(torch.cat([x * (1 - m), m.expand(-1, 1, x.shape[2], -1)], 1), pool=False))


def batches(n, bs, shuffle, rng):
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, bs): yield idx[i:i + bs]


def train_mae(Xn, seed, epochs):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); m = MaskAE().to(DEV)
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4); X = torch.tensor(Xn)
    for ep in range(epochs):
        m.train()
        for b in batches(len(X), 32, True, rng):
            x = X[b].to(DEV); mk = (torch.rand(len(b), 1, 1, V, device=DEV) < 0.3).float()
            loss = (((m(x, mk) - x) ** 2) * mk).sum() / (mk.sum() * x.shape[1] * x.shape[2] + 1e-6)
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); return m


@torch.no_grad()
def score_mae(m, Xn, K=8, seed=123):
    g = torch.Generator(device="cpu").manual_seed(seed); X = torch.tensor(Xn); out = []
    masks = [(torch.rand(1, 1, 1, V, generator=g) < 0.3).float() for _ in range(K)]
    for b in batches(len(X), 64, False, None):
        x = X[b].to(DEV); s = 0
        for mk in masks:
            mk = mk.to(DEV).expand(len(b), -1, -1, -1)
            s = s + (((m(x, mk) - x) ** 2) * mk).sum((1, 2, 3)) / (mk.sum((1, 2, 3)) * x.shape[1] * x.shape[2] + 1e-6)
        out.append((s / K).cpu().numpy())
    return np.concatenate(out)


def train_svdd(Xn, seed, epochs):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = STGCN().to(DEV)
    head = nn.Linear(128, 64, bias=False).to(DEV); X = torch.tensor(Xn)
    with torch.no_grad():
        net.eval(); c = torch.cat([head(net(X[b].to(DEV))) for b in batches(len(X), 64, False, None)]).mean(0)
        c[(c.abs() < 0.01)] = 0.01
    opt = torch.optim.AdamW(list(net.parameters()) + list(head.parameters()), 1e-4, weight_decay=1e-5)
    for ep in range(epochs):
        net.train()
        for b in batches(len(X), 32, True, rng):
            loss = ((head(net(X[b].to(DEV))) - c) ** 2).sum(1).mean(); opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    @torch.no_grad()
    def score(Z):
        Z = torch.tensor(Z); return np.concatenate([((head(net(Z[b].to(DEV))) - c) ** 2).sum(1).cpu().numpy() for b in batches(len(Z), 64, False, None)])
    return score


def train_clf(Xn, y, seed, epochs, ref_mask):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); k = int(y.max()) + 1
    net, head = STGCN().to(DEV), nn.Linear(128, k).to(DEV); X, Y = torch.tensor(Xn), torch.tensor(y)
    w = torch.tensor(len(y) / (k * np.bincount(y, minlength=k) + 1e-6), dtype=torch.float32, device=DEV)
    opt = torch.optim.AdamW(list(net.parameters()) + list(head.parameters()), 1e-3, weight_decay=1e-4)
    for ep in range(epochs):
        net.train()
        for b in batches(len(X), 32, True, rng):
            loss = Fnn.cross_entropy(head(net(X[b].to(DEV))), Y[b].to(DEV), weight=w); opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    @torch.no_grad()
    def emb(Z):
        Z = torch.tensor(Z); f = np.concatenate([net(Z[b].to(DEV)).cpu().numpy() for b in batches(len(Z), 64, False, None)])
        return f, head(torch.tensor(f, device=DEV)).cpu().numpy()
    ftr, _ = emb(Xn[ref_mask]); maha = maha_fit(ftr)
    def scores(Z):
        f, lg = emb(Z); p = torch.softmax(torch.tensor(lg), 1).numpy()
        return {"D3_msp": -p.max(1), "D3_energy": -torch.logsumexp(torch.tensor(lg), 1).numpy(), "D3_maha": maha(f)}
    return scores

# %% [markdown]
# ## Part 1: controlled shifts (timing vs amplitude)

# %%
SHIFTS = [("lag", 45), ("lag", 90), ("amp", 0.6), ("amp", 0.3)]
EP = {"mae": int((5 if SMOKE else 60) * EPOCH_MULT), "svdd": int((3 if SMOKE else 40) * EPOCH_MULT), "clf": int((3 if SMOKE else 40) * EPOCH_MULT)}


def labels_for(cohort, recs):
    if cohort == "PD-GaM": return np.array([min(int(r["updrs"]), 2) if r["updrs"] is not None else -1 for r in recs])
    return np.array([{"healthy-control": 0, "parkinson": 1, "other-diseases": 2}.get(str(r["other"]), -1) for r in recs])


def is_ref(cohort, r):
    return (r["updrs"] is not None and int(r["updrs"]) == 0) if cohort == "PD-GaM" else str(r["other"]) == "healthy-control"


def part1(cohort):
    allw = [w for w in WALKS[cohort] if labels_for(cohort, [w[1]])[0] >= 0]
    ref = [w for w in allw if is_ref(cohort, w[1])]
    marg = int(np.ceil(max(2 * 60.0 / r["cadence"] * r["fps"] for _, r in ref) * 0.25)) + 1
    allw = [w for w in allw if len(w[0]) - 2 * marg >= 32]; ref = [w for w in allw if is_ref(cohort, w[1])]
    sid_all = np.array([w[1]["subject"] for w in allw]); sid_ref = np.array([w[1]["subject"] for w in ref])
    y_all = labels_for(cohort, [w[1] for w in allw]); isref_all = np.array([is_ref(cohort, w[1]) for w in allw])
    res = {"n_ref_walks": len(ref), "n_ref_subjects": int(len(np.unique(sid_ref))), "margin": marg, "splits": []}
    rng = np.random.default_rng(0)
    for sp in range(N_SPLITS):
        t0 = time.time(); us = np.unique(sid_ref); tr = set(rng.permutation(us)[: int(.7 * len(us))])
        trm = np.isin(sid_ref, list(tr)); te = [w for w, m in zip(ref, trm) if not m]
        Xtr = to_X([P[marg:len(P) - marg] for (P, _), m in zip(ref, trm) if m]); Xte = to_X([P[marg:len(P) - marg] for P, _ in te])
        Xsh = {f"{k}{v}": to_X([perturb(P, r, k, v, marg) for P, r in te]) for k, v in SHIFTS}
        href, Htr = hand_feats(Xtr); Hte = hand_feats(Xte, href)[1]; Hsh = {s: hand_feats(X, href)[1] for s, X in Xsh.items()}
        S_in, S_out = {}, {s: {} for s in Xsh}
        for fam in ["ERP", "KIN"]:
            f = maha_fit(Htr[fam]); S_in[fam] = f(Hte[fam])
            for s in Xsh: S_out[s][fam] = f(Hsh[s][fam])
        Ntr, Nte = to_net(Xtr), to_net(Xte); Nsh = {s: to_net(X) for s, X in Xsh.items()}
        mae = train_mae(Ntr, sp, EP["mae"]); S_in["D1_mae"] = score_mae(mae, Nte)
        for s in Xsh: S_out[s]["D1_mae"] = score_mae(mae, Nsh[s])
        sv = train_svdd(Ntr, sp, EP["svdd"]); S_in["D2_svdd"] = sv(Nte)
        for s in Xsh: S_out[s]["D2_svdd"] = sv(Nsh[s])
        # D3: classifier on all labelled training-subject walks (not perturbed), reference = its class-0 walks
        nonref = np.unique(sid_all[~np.isin(sid_all, sid_ref)]); rs = np.random.default_rng(100 + sp)
        tr_c = tr | set(rs.permutation(nonref)[: int(.7 * len(nonref))])   # classifier also sees patients-only subjects
        trs = np.isin(sid_all, list(tr_c)) & ~(isref_all & ~np.isin(sid_all, list(tr))); Xc = to_X([P[marg:len(P) - marg] for (P, _), m in zip(allw, trs) if m])
        clf = train_clf(to_net(Xc), y_all[trs], sp, EP["clf"], isref_all[trs])
        d3in = clf(Nte); S_in.update(d3in)
        for s in Xsh: S_out[s].update(clf(Nsh[s]))
        A = {s: {k: auc(S_in[k], S_out[s][k]) for k in S_in} for s in Xsh}
        # C3 typing: percentile of each perturbed walk on ERP and KIN axes vs held-out clean walks
        pct = lambda k, x: np.searchsorted(np.sort(S_in[k]), x) / len(S_in[k])
        typing = {}
        for s in ["lag90", "amp0.3"]:
            deep_keys = ["D1_mae", "D2_svdd", "D3_msp", "D3_energy", "D3_maha"]
            best = max(deep_keys, key=lambda k: A[s][k])
            flag = S_out[s][best] > np.quantile(S_in[best], .95)
            pe, pk = pct("ERP", S_out[s]["ERP"]), pct("KIN", S_out[s]["KIN"])
            right = (pe > pk) if s.startswith("lag") else (pk > pe)
            typing[s] = {"flagged_by": best, "n_flagged": int(flag.sum()), "share_right_type": float(right[flag].mean()) if flag.any() else None,
                         "share_right_type_all": float(right.mean())}
        res["splits"].append({"auroc": A, "typing": typing, "sec": round(time.time() - t0)})
        print(cohort, "split", sp, {s: {k: round(v, 3) for k, v in a.items()} for s, a in A.items()}, typing, flush=True)
    return res


R1 = {c: part1(c) for c in ["DNE", "PD-GaM"]}

# %% [markdown]
# ## Part 2: real patients (one-class deep detectors vs and with ERP)

# %%
SETTINGS = {"DNE_PD": ("DNE", lambda r: str(r["other"]) == "healthy-control", lambda r: str(r["other"]) == "parkinson"),
            "DNE_other": ("DNE", lambda r: str(r["other"]) == "healthy-control", lambda r: str(r["other"]) == "other-diseases"),
            "PDGaM_2plus": ("PD-GaM", lambda r: r["updrs"] is not None and int(r["updrs"]) == 0, lambda r: r["updrs"] is not None and int(r["updrs"]) >= 2)}


def part2(name):
    c, fref, food = SETTINGS[name]
    ref = [w for w in WALKS[c] if fref(w[1])]; ood = [w for w in WALKS[c] if food(w[1])]
    sr = np.array([w[1]["subject"] for w in ref]); so = np.array([w[1]["subject"] for w in ood])
    rng = np.random.default_rng(1); out = []
    for sp in range(N_SPLITS):
        us = np.unique(sr); tr = set(rng.permutation(us)[: int(.7 * len(us))]); trm = np.isin(sr, list(tr))
        Xtr = to_X([P for (P, _), m in zip(ref, trm) if m]); Xte = to_X([P for (P, _), m in zip(ref, trm) if not m])
        om = ~np.isin(so, list(tr)); Xo = to_X([P for (P, _), m in zip(ood, om) if m])
        href, Htr = hand_feats(Xtr); Hte, Ho = hand_feats(Xte, href)[1], hand_feats(Xo, href)[1]
        spd = lambda ws: np.array([[w[1]["speed"], w[1]["cadence"]] for w in ws])
        rtr = [w for w, m in zip(ref, trm) if m]; rte = [w for w, m in zip(ref, trm) if not m]; ro = [w for w, m in zip(ood, om) if m]
        Htr["KINSPD"], Hte["KINSPD"], Ho["KINSPD"] = (np.hstack([H["KIN"], spd(w)]) for H, w in [(Htr, rtr), (Hte, rte), (Ho, ro)])
        si, sout = {}, {}
        for fam in ["ERP", "KINSPD"]:
            f = maha_fit(Htr[fam]); si[fam], sout[fam] = f(Hte[fam]), f(Ho[fam])
        Ntr, Nte, No = to_net(Xtr), to_net(Xte), to_net(Xo)
        mae = train_mae(Ntr, sp, EP["mae"]); si["D1_mae"], sout["D1_mae"] = score_mae(mae, Nte), score_mae(mae, No)
        sv = train_svdd(Ntr, sp, EP["svdd"]); si["D2_svdd"], sout["D2_svdd"] = sv(Nte), sv(No)
        A = {k: auc(si[k], sout[k]) for k in si}
        rk = lambda k: (np.searchsorted(np.sort(si[k]), si[k]) / len(si[k]), np.searchsorted(np.sort(si[k]), sout[k]) / len(si[k]))
        for d in ["D1_mae", "D2_svdd"]:
            for other in ["ERP", "KINSPD"]:
                a, b = rk(d), rk(other); A[f"{d}+{other}"] = auc((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        out.append(A); print(name, "split", sp, {k: round(v, 3) for k, v in A.items()}, flush=True)
    return out


R2 = {n: part2(n) for n in SETTINGS}

# %% [markdown]
# ## Verdicts against the pre-written criteria

# %%
def mean_auc(res, s, k): return float(np.mean([sp["auroc"][s][k] for sp in res["splits"]]))
DEEP = ["D1_mae", "D2_svdd", "D3_msp", "D3_energy", "D3_maha"]
summ = {}
for c, res in R1.items():
    summ[c] = {s: {k: round(mean_auc(res, s, k), 3) for k in ["ERP", "KIN"] + DEEP} for s in ["lag45", "lag90", "amp0.6", "amp0.3"]}
valid = all(max(summ[c]["amp0.3"][k] for k in DEEP) >= 0.75 for c in summ)
gap = {c: summ[c]["lag90"]["ERP"] - max(summ[c]["lag90"][k] for k in DEEP) for c in summ}
c1 = "pass" if all(g >= 0.10 for g in gap.values()) else ("fail" if all(g <= 0.03 for g in gap.values()) else "partial")
# best one-class deep detector chosen on the controlled shifts (mean over the four shifts and both sets)
oc = max(["D1_mae", "D2_svdd"], key=lambda k: np.mean([summ[c][s][k] for c in summ for s in summ[c]]))
p2 = {n: {k: round(float(np.mean([sp[k] for sp in v])), 3) for k in v[0]} for n, v in R2.items()}
c2_wins = [n for n in p2 if p2[n][f"{oc}+ERP"] - p2[n][oc] >= 0.02]
c3 = {c: {s: float(np.mean([sp["typing"][s]["share_right_type"] for sp in R1[c]["splits"] if sp["typing"][s]["share_right_type"] is not None] or [np.nan]))
          for s in ["lag90", "amp0.3"]} for c in R1}
c3_pass = all(v >= 0.8 for d in c3.values() for v in d.values())
verdict = {"validity_deep_trained": valid, "C1_deep_misses_timing": c1, "C1_gap_ERP_minus_best_deep_lag90": gap,
           "C2_best_oneclass": oc, "C2_settings_where_ERP_adds": c2_wins, "C2": "pass" if len(c2_wins) >= 2 else "fail",
           "C3_share_right_type": c3, "C3": "pass" if c3_pass else "fail"}
print(json.dumps(summ, indent=1)); print(json.dumps(p2, indent=1)); print(json.dumps(verdict, indent=1))
json.dump({"smoke": SMOKE, "epochs": EP, "part1": R1, "part2": R2, "summary_part1": summ, "summary_part2": p2, "verdict": verdict},
          open(os.path.join(OUT, "erp_ood_deep_check.json"), "w"), indent=1, default=float)
print("saved", os.path.join(OUT, "erp_ood_deep_check.json"))
