"""Per-walk feature families for the ERP x OOD experiments (no labels used).
ERP: 12 clinical joint pairs x (PLV, mean cos, mean sin, sd of phase-distance diff) -> 48
ERP_ALL: every bone pair x (cos, sin, PLV) (upper triangle)  -> 3*C(23,2)
KIN: per bone, sd of the segment signal (amplitude) + mean unit direction (posture) -> 23*4
SPD: speed, cadence
Usage: python -I features.py <trackB_out> <dne_out> <elc_dir> <out.npz>"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
TB = os.path.abspath(os.path.join(HERE, "..", "..", "trackB_carepd"))
sys.path.insert(0, TB); sys.path.insert(0, os.path.abspath(os.path.join(TB, "..", "..")))
import numpy as np
from carepd_additive import CFG, CONCEPTS, resample_seq, KINEMATIC_TREE
from erp_graph.erp import build_phase_graph, bones, segment_signals, resample
from twobranch_cpu import PAIRS


CROP = float(os.environ.get("CROP_STEPS", "0"))   # post hoc E1b: centre-crop each walk to this many steps


def crop(P, r):
    if CROP <= 0: return P
    cad, fps = r.get("cadence"), r.get("fps")
    if not cad or not fps or not np.isfinite(cad): return None
    n = int(round(CROP * 60.0 / cad * fps))
    if n > len(P) or n < 16: return None
    s = (len(P) - n) // 2; return P[s:s + n]


def load(src, recname="records.json", filt=None):
    recs = json.load(open(os.path.join(src, recname)))
    key = {(r["cohort"], f'{r["subject"]}/{r["walk"]}'): r for r in recs}
    X, R = [], []
    for f in sorted(os.listdir(src)):
        if not (f.startswith("joints_") and f.endswith(".npz")): continue
        c = f[len("joints_"):-4]; d = np.load(os.path.join(src, f), allow_pickle=True)  # project's own file
        for P, i in zip(d["joints"], d["ids"]):
            r = key.get((c, str(i)))
            if r is None or "error" in r: continue
            P = crop(P, r)
            if P is None: continue
            X.append(resample_seq(P, CFG.resample_T)); R.append(r)
    return X, R


def main(tb, dne, elc, out):
    X, R = [], []
    for src in (tb, dne):
        a, b = load(src); X += a; R += b
    if elc and os.path.isdir(elc):
        a, b = load(elc); X += a; R += b
    X = np.stack(X).astype(np.float32).transpose(0, 2, 3, 1)   # N,J,D,T
    print("walks", X.shape, flush=True)
    g = build_phase_graph(X, KINEMATIC_TREE, CFG, None); names = g.node_names
    pidx = {tuple(p): i for i, p in enumerate(g.pairs)}
    ERP, en = [], []
    for c in PAIRS:
        a, b = CONCEPTS[c]; e = g.edge[:, pidx[tuple(sorted((names.index(a), names.index(b))))]]
        cs, sn = e[:, 0].mean(-1), e[:, 1].mean(-1)
        ERP += [np.sqrt(cs ** 2 + sn ** 2), cs, sn, e[:, 2].std(-1)]
        en += [f"{c}:plv", f"{c}:cos", f"{c}:sin", f"{c}:dr_sd"]
    ERP = np.stack(ERP, 1)
    st = g.static  # (N, npairs, 5): cos, sin, plv, dr_mean, dr_sd
    ERP_ALL = st[:, :, [0, 1, 2]].reshape(len(X), -1)
    # KIN: amplitude + posture of every bone
    pos = resample(X[:, :, :3], CFG.resample_T); bl = bones(KINEMATIC_TREE)
    sig, _ = segment_signals(pos, bl, g.ref)
    a = pos[:, [p for p, _ in bl]]; b = pos[:, [q for _, q in bl]]; u = b - a
    u = u / (np.linalg.norm(u, axis=2, keepdims=True) + 1e-8)
    KIN = np.concatenate([sig.std(-1), u.mean(-1).reshape(len(X), -1)], 1)
    kn = [f"{n}:amp" for n in names] + [f"{n}:dir{k}" for n in names for k in "xyz"]
    SPD = np.array([[r.get("speed", np.nan), r.get("cadence", np.nan)] for r in R], float)
    meta = {k: np.array([str(r.get(k)) for r in R]) for k in ["cohort", "subject", "walk", "updrs", "medication", "other", "task"]}
    np.savez_compressed(out, ERP=ERP, ERP_ALL=ERP_ALL, KIN=KIN, SPD=SPD, erp_names=np.array(en), kin_names=np.array(kn),
                        pair_names=np.array([f"{names[i]}|{names[j]}" for i, j in g.pairs]), **meta)
    print("saved", out, ERP.shape, ERP_ALL.shape, KIN.shape)


if __name__ == "__main__":
    main(*sys.argv[1:])
