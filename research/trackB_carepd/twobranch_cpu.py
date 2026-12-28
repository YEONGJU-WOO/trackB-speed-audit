"""ERP-Concept two-branch additive model, small CPU version (numpy only).

score = 3 * sigmoid(b + sum_k f_k(coordination pair k) + sum_m g_m(body part m) + h(speed))
- coordination branch: 12 clinically named joint pairs; each pair's ERP time series
  (cos and sin of relative phase angle, relative phase distance, every frame of the
  128-frame walk) is summarised by a fixed temporal descriptor (mean, std, low-frequency
  spectrum, windowed phase locking) and passed through its own small MLP -> one scalar.
- movement branch: 5 body parts (trunk, arms, legs); joint positions centred on the
  body's mean joint position, in the walking-heading frame, scaled by leg length, and
  their velocities; same descriptor + own MLP -> one scalar.
- speed: its own 1-input MLP -> one scalar.
This is a stand-in for per-pair temporal CNNs: the descriptor is fixed, the readout
per term is learned. torch is not installed here, so everything is numpy with hand
written gradients. Protocol = the pooled one used for the 0.446 speed-curve result:
subject GroupKFold-5, BMCLab weight 5, weighted MAE and F1(0-2).
Usage: python -I twobranch_cpu.py <extract_out_dir> <out.json>"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from carepd_additive import CFG, CONCEPTS, CLIN, resample_seq, build_phase_graph, KINEMATIC_TREE
from carepd_gam import group_kfold, metrics
from pd_concepts import heading_frame
from smpl_fk import J

PAIRS = ["bilat_thigh", "bilat_shank", "bilat_uarm", "intra_leg_L", "intra_leg_R", "intra_arm_L",
         "intra_arm_R", "pelvis_thorax", "contra_armL_legR", "contra_armR_legL", "trunk_seg", "head_trunk"]
PARTS = {"trunk": ["pelvis", "spine1", "spine2", "spine3", "neck", "head"],
         "arm_L": ["L_shoulder", "L_elbow", "L_wrist"], "arm_R": ["R_shoulder", "R_elbow", "R_wrist"],
         "leg_L": ["L_hip", "L_knee", "L_ankle", "L_foot"], "leg_R": ["R_hip", "R_knee", "R_ankle", "R_foot"]}
NF = 6   # low-frequency bins


def desc(S, nf=NF):
    """S: (N, C, T) channels over time -> (N, C*(3+nf)) temporal descriptor."""
    N, C, T = S.shape
    F = np.abs(np.fft.rfft(S - S.mean(-1, keepdims=True), axis=-1))[..., 1:nf + 1] / T
    W = S.reshape(N, C, 4, T // 4).mean(-1).std(-1)                   # slow drift across quarters
    return np.concatenate([S.mean(-1), S.std(-1), W, F.reshape(N, -1)], 1)


def erp_desc(edge):
    """edge: (N, 3, T) [cos dphi, sin dphi, dr] -> descriptor incl. windowed PLV."""
    d = desc(edge)
    c, s = edge[:, 0].reshape(len(edge), 4, -1).mean(-1), edge[:, 1].reshape(len(edge), 4, -1).mean(-1)
    plv_w = np.sqrt(c ** 2 + s ** 2)
    return np.concatenate([d, plv_w.mean(1, keepdims=True), plv_w.std(1, keepdims=True)], 1)


def movement_blocks(X):
    """X: (N, 24, 3, T) joints -> {part: descriptor}"""
    N, _, _, T = X.shape; out = {}
    P = X.transpose(0, 3, 1, 2)                                          # (N,T,24,3)
    H = np.zeros_like(P)
    for n in range(N):
        f, lat = heading_frame(P[n]); up = np.array([0, 1.0, 0])
        c = P[n] - P[n].mean(1, keepdims=True)                           # body-centred
        leg = np.median(np.linalg.norm(P[n][:, J["L_knee"]] - P[n][:, J["L_hip"]], axis=1)
                        + np.linalg.norm(P[n][:, J["L_ankle"]] - P[n][:, J["L_knee"]], axis=1))
        H[n] = np.stack([np.einsum("tjk,tk->tj", c, f), c @ up, np.einsum("tjk,tk->tj", c, lat)], -1) / leg
    V = np.gradient(H, axis=1) * T / 4.0                                 # per-walk normalised time
    for part, js in PARTS.items():
        idx = [J[j] for j in js]
        pos = H[:, :, idx].reshape(N, T, -1).transpose(0, 2, 1)
        vel = V[:, :, idx].reshape(N, T, -1).transpose(0, 2, 1)
        out[part] = np.concatenate([desc(pos, 3), desc(vel, 3)], 1)   # fewer bins: many channels
    return out


class AdditiveNet:
    """terms: list of (name, X) -> score = 3*sigmoid(b + sum MLP_k(X_k))."""

    def __init__(self, dims, H=8, wd=1e-3, seed=0):
        r = np.random.default_rng(seed); self.wd = wd if np.ndim(wd) else [wd] * len(dims)
        self.p = [dict(W1=r.normal(0, 1 / np.sqrt(d), (d, H)), b1=np.zeros(H), w2=r.normal(0, 0.1, H)) for d in dims]
        self.b = 0.0

    def terms(self, Xs):
        hs = [np.tanh(X @ p["W1"] + p["b1"]) for X, p in zip(Xs, self.p)]
        return hs, np.stack([h @ p["w2"] for h, p in zip(hs, self.p)], 1)

    def predict(self, Xs):
        return 3 / (1 + np.exp(-(self.b + self.terms(Xs)[1].sum(1))))

    def fit(self, Xs, y, w, Xv, yv, wv, epochs=1500, lr=3e-2):
        W = w / w.sum(); state = {}
        best = (wv @ np.abs(self.predict(Xv) - yv) / wv.sum(), [{k: v.copy() for k, v in p.items()} for p in self.p] + [self.b], 0)
        def adam(key, g, val, t):
            m, v = state.get(key, (0, 0)); m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
            state[key] = (m, v); return val - lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        for t in range(1, epochs + 1):
            hs, T_ = self.terms(Xs); z = self.b + T_.sum(1); s = 1 / (1 + np.exp(-z)); yh = 3 * s
            gz = W * np.sign(yh - y) * 3 * s * (1 - s)
            self.b = adam("b", gz.sum(), self.b, t)
            for k, (X, h, p) in enumerate(zip(Xs, hs, self.p)):
                dpre = (gz[:, None] * p["w2"]) * (1 - h * h)
                p["w2"] = adam((k, "w2"), h.T @ gz + self.wd[k] * p["w2"], p["w2"], t)
                p["W1"] = adam((k, "W1"), X.T @ dpre + self.wd[k] * p["W1"], p["W1"], t)
                p["b1"] = adam((k, "b1"), dpre.sum(0), p["b1"], t)
            if t % 25 == 0:
                e = wv @ np.abs(self.predict(Xv) - yv) / wv.sum()
                if e < best[0]: best = (e, [{k: v.copy() for k, v in p.items()} for p in self.p] + [self.b], t)
        self.p, self.b = best[1][:-1], best[1][-1]; self.best_epoch = best[2]
        return self


def standardise(tr, *others):
    mu, sd = tr.mean(0), tr.std(0) + 1e-6
    return [(a - mu) / sd for a in (tr,) + others]


def main(src, out, seeds=3):
    t0 = time.time()
    recs = json.load(open(os.path.join(src, "records.json")))
    key = {(r["cohort"], f'{r["subject"]}/{r["walk"]}'): r for r in recs}
    X, sp, y, subj, coh = [], [], [], [], []
    for f in sorted(os.listdir(src)):
        if not f.startswith("joints_"): continue
        c = f[len("joints_"):-4]; d = np.load(os.path.join(src, f), allow_pickle=True)   # our own file
        for P, i in zip(d["joints"], d["ids"]):
            r = key[(c, str(i))]
            if r.get("updrs") is None or "error" in r: continue
            X.append(resample_seq(P, CFG.resample_T)); sp.append(r["speed"])
            y.append(float(r["updrs"])); subj.append(f"{c}:{r['subject']}"); coh.append(c)
    X = np.stack(X).transpose(0, 2, 3, 1); sp = np.array(sp)[:, None]
    y = np.array(y); subj = np.array(subj); coh = np.array(coh); w = np.where(coh == "BMCLab", 5.0, 1.0)
    fold = group_kfold(subj, w, 5)
    MOV = movement_blocks(X); print("movement features", {k: v.shape[1] for k, v in MOV.items()}, round(time.time() - t0), "s", flush=True)
    variants = {"speed_only": (False, False), "movement": (True, False), "erp": (False, True), "both": (True, True),
                "speed+movement_staged": (True, False), "speed+erp_staged": (False, True), "speed+both_staged": (True, True)}
    STAGED_WD = 3e-2
    P = {v: np.zeros(len(y)) for v in variants}; share = {v: [] for v in variants}; epochs = {v: [] for v in variants}
    term_names = {}
    for k in range(5):
        tr, te = fold != k, fold == k
        gtr = build_phase_graph(X[tr], KINEMATIC_TREE, CFG, None); gte = build_phase_graph(X[te], KINEMATIC_TREE, CFG, gtr.ref)
        names = gtr.node_names; pidx = {tuple(p): i for i, p in enumerate(gtr.pairs)}
        ERP_tr, ERP_te = {}, {}
        for c in PAIRS:
            a, b = CONCEPTS[c]; i = pidx[tuple(sorted((names.index(a), names.index(b))))]
            ERP_tr[c], ERP_te[c] = erp_desc(gtr.edge[:, i]), erp_desc(gte.edge[:, i])
        us = np.unique(subj[tr]); rng = np.random.default_rng(k); val_s = set(rng.choice(us, max(3, len(us) // 7), replace=False))
        va = np.array([s in val_s for s in subj[tr]]); fit = ~va; speed_nets = {}
        for v, (um, ue) in variants.items():
            blocks_tr = [("speed", sp[tr]), *(((m, MOV[m][tr]) for m in PARTS) if um else ()), *(((c, ERP_tr[c]) for c in PAIRS) if ue else ())]
            blocks_te = [("speed", sp[te]), *(((m, MOV[m][te]) for m in PARTS) if um else ()), *(((c, ERP_te[c]) for c in PAIRS) if ue else ())]
            Ztr, Zte = zip(*[standardise(a[1], b[1]) for a, b in zip(blocks_tr, blocks_te)])
            term_names[v] = [b[0] for b in blocks_tr]
            preds, contr = [], []
            for s in range(seeds):
                dims = [z.shape[1] for z in Ztr]
                if v.endswith("_staged"):
                    net = AdditiveNet(dims, wd=[1e-3] + [STAGED_WD] * (len(dims) - 1), seed=100 * k + s)
                    net.p[0] = {kk: vv.copy() for kk, vv in speed_nets[s].p[0].items()}; net.b = speed_nets[s].b
                    for q in net.p[1:]: q["w2"][:] = 0.0
                    net.fit([z[fit] for z in Ztr], y[tr][fit], w[tr][fit], [z[va] for z in Ztr], y[tr][va], w[tr][va], lr=1e-2)
                else:
                    net = AdditiveNet(dims, seed=100 * k + s).fit(
                        [z[fit] for z in Ztr], y[tr][fit], w[tr][fit], [z[va] for z in Ztr], y[tr][va], w[tr][va])
                if v == "speed_only": speed_nets[s] = net
                preds.append(net.predict(list(Zte))); T_ = net.terms(list(Zte))[1]
                contr.append(np.abs(T_ - T_.mean(0)).mean(0)); epochs[v].append(net.best_epoch)
            P[v][te] = np.mean(preds, 0); share[v].append(np.mean(contr, 0))
        print("fold", k, {v: round(metrics(y[te], P[v][te], w[te])["mae"], 3) for v in P}, round(time.time() - t0), "s", flush=True)
    res = dict(protocol="subject GroupKFold-5, BMCLab weight 5; reference: speed curve 0.446",
               metrics={v: metrics(y, p, w) for v, p in P.items()},
               per_fold_mae={v: [metrics(y[fold == k], P[v][fold == k], w[fold == k])["mae"] for k in range(5)] for v in P},
               per_cohort_mae={c: {v: metrics(y[coh == c], P[v][coh == c], w[coh == c])["mae"] for v in P} for c in sorted(set(coh))},
               mean_abs_term=dict((v, dict(zip(term_names[v], np.mean(share[v], 0).round(4).tolist()))) for v in P),
               best_epochs=epochs)
    for v in P:
        m = res["mean_abs_term"][v]; tot = sum(m.values())
        res.setdefault("branch_share", {})[v] = {
            "speed": m["speed"] / tot, "movement": sum(m.get(p, 0) for p in PARTS) / tot,
            "erp": sum(m.get(c, 0) for c in PAIRS) / tot}
    np.savez(os.path.join(os.path.dirname(out) or ".", "twobranch_predictions.npz"), y=y, w=w, fold=fold, coh=coh, subj=subj, **P)
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({v: {k: round(x, 3) for k, x in m.items()} for v, m in res["metrics"].items()}, indent=1))
    print(json.dumps(res["branch_share"], indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
