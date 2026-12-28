"""E4: controlled shifts on real healthy-ish walks.
coupling shift: the left-arm chain (shoulder, elbow, wrist, relative to the collar) is delayed by phi degrees of a
                stride; every bone keeps its own waveform and amplitude, only the timing between limbs changes.
amplitude shift: the same chain's motion about its mean pose is scaled by a (arm swing reduced), timing unchanged.
Detectors fitted on clean reference walks of held-out-free subjects; OOD = perturbed copies of held-out walks.
Usage: python -I coupling_shift.py <trackB_out> <dne_out> <out.json>"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
TB = os.path.abspath(os.path.join(HERE, "..", "..", "trackB_carepd"))
sys.path.insert(0, TB); sys.path.insert(0, os.path.abspath(os.path.join(TB, "..", "..")))
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
from sklearn.decomposition import PCA
from carepd_additive import CFG, CONCEPTS, resample_seq, KINEMATIC_TREE
from erp_graph.erp import build_phase_graph, bones, segment_signals, resample
from twobranch_cpu import PAIRS, desc

ARM, COLLAR = [16, 18, 20], 13


def load(src, keep):
    recs = json.load(open(os.path.join(src, "records.json")))
    key = {(r["cohort"], f'{r["subject"]}/{r["walk"]}'): r for r in recs}
    out = []
    for f in sorted(os.listdir(src)):
        if not (f.startswith("joints_") and f.endswith(".npz")): continue
        c = f[len("joints_"):-4]; d = np.load(os.path.join(src, f), allow_pickle=True)
        for P, i in zip(d["joints"], d["ids"]):
            r = key.get((c, str(i)))
            if r is None or "error" in r or not keep(r) or not r.get("cadence"): continue
            out.append((P.astype(np.float32), r))
    return out


def perturb(P, r, kind, val, margin):
    stride = 2 * 60.0 / r["cadence"] * r["fps"]
    Q = P.copy()
    if kind == "lag":
        L = int(round(val / 360.0 * stride))
        rel = P[:, ARM] - P[:, [COLLAR]]
        Q[:, ARM] = P[:, [COLLAR]] + np.roll(rel, L, axis=0)
    elif kind == "amp":
        rel = P[:, ARM] - P[:, [COLLAR]]; m = rel.mean(0, keepdims=True)
        Q[:, ARM] = P[:, [COLLAR]] + m + val * (rel - m)
    return Q[margin:len(P) - margin]


def feats(seqs, ref=None):
    X = np.stack([resample_seq(P, CFG.resample_T) for P in seqs]).transpose(0, 2, 3, 1)
    g = build_phase_graph(X, KINEMATIC_TREE, CFG, ref); names = g.node_names
    pidx = {tuple(p): i for i, p in enumerate(g.pairs)}; E = []
    for c in PAIRS:
        a, b = CONCEPTS[c]; e = g.edge[:, pidx[tuple(sorted((names.index(a), names.index(b))))]]
        cs, sn = e[:, 0].mean(-1), e[:, 1].mean(-1); E += [np.sqrt(cs ** 2 + sn ** 2), cs, sn, e[:, 2].std(-1)]
    pos = resample(X[:, :, :3], CFG.resample_T); bl = bones(KINEMATIC_TREE)
    sig, _ = segment_signals(pos, bl, g.ref)
    a = pos[:, [p for p, _ in bl]]; b = pos[:, [q for _, q in bl]]; u = b - a
    u = u / (np.linalg.norm(u, axis=2, keepdims=True) + 1e-8)
    return g.ref, {"ERP": np.stack(E, 1), "ERP_ALL": g.static[:, :, [0, 1, 2]].reshape(len(X), -1),
                   "KIN": np.concatenate([sig.std(-1), u.mean(-1).reshape(len(X), -1)], 1),
                   "SPEC": desc(sig), "RAW": sig.reshape(len(X), -1)}


def maha(Xtr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; lw = LedoitWolf().fit((Xtr - mu) / sd)
    return lambda Y: lw.mahalanobis(np.nan_to_num((Y - mu) / sd))


def pca_recon(Xtr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; p = PCA(0.95).fit((Xtr - mu) / sd)
    return lambda Y: ((Y - mu) / sd - p.inverse_transform(p.transform((Y - mu) / sd))).__pow__(2).sum(1)


def run(walks, name, nsplit=10):
    sid = np.array([f'{r["cohort"]}:{r["subject"]}' for _, r in walks])
    marg = int(np.ceil(max(2 * 60.0 / r["cadence"] * r["fps"] for _, r in walks) * 0.25)) + 1
    ok = [i for i, (P, _) in enumerate(walks) if len(P) - 2 * marg >= 32]
    walks = [walks[i] for i in ok]; sid = sid[ok]
    shifts = [("lag", 45), ("lag", 90), ("amp", 0.6), ("amp", 0.3)]
    res = {"n_walks": len(walks), "n_subjects": int(len(np.unique(sid))), "margin_frames": marg}
    rng = np.random.default_rng(0); acc = {}
    for _ in range(nsplit):
        u = np.unique(sid); tr = set(rng.permutation(u)[: int(.7 * len(u))]); trm = np.isin(sid, list(tr))
        clean = [P[marg:len(P) - marg] for P, _ in walks]
        ref, Ftr = feats([c for c, m in zip(clean, trm) if m])
        _, Fte = feats([c for c, m in zip(clean, trm) if not m], ref)
        te_w = [w for w, m in zip(walks, trm) if not m]
        Fsh = {s: feats([perturb(P, r, *s, marg) for P, r in te_w], ref)[1] for s in shifts}
        for fam in Ftr:
            for det, mk in [("maha", maha), ("pcarecon", pca_recon)]:
                if det == "pcarecon" and fam != "RAW": continue
                if det == "maha" and fam == "RAW": continue
                f = mk(Ftr[fam], None); si = f(Fte[fam])
                for s in shifts:
                    so = f(Fsh[s][fam]); k = f"{fam}/{det}"
                    acc.setdefault(k, {}).setdefault(f"{s[0]}{s[1]}", []).append(
                        roc_auc_score(np.r_[np.zeros(len(si)), np.ones(len(so))], np.r_[si, so]))
    res["auroc"] = {k: {s: [float(np.mean(v)), float(np.std(v))] for s, v in d.items()} for k, d in acc.items()}
    print(name, json.dumps({k: {s: round(v[0], 3) for s, v in d.items()} for k, d in res["auroc"].items()}), flush=True)
    return res


if __name__ == "__main__":
    tb, dne, out = sys.argv[1:]
    R = {"DNE_healthy": run(load(dne, lambda r: r.get("other") == "healthy-control"), "DNE_healthy"),
         "PDGaM_updrs0": run(load(tb, lambda r: r["cohort"] == "PD-GaM" and r.get("updrs") == 0), "PDGaM_updrs0", nsplit=5)}
    json.dump(R, open(out, "w"), indent=1)
