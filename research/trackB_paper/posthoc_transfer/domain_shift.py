"""Post-hoc input-shift check on CARE-PD (MotionBERT). Plan and verdict rules: PLAN.md (written before running)."""
import sys, os, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "deep")); sys.path.insert(0, os.path.join(HERE, "..", "..", "trackB_carepd"))
import carepd_deep as D
from safe_pickle import safe_load
from smpl_fk import fk
import torch
torch.set_num_threads(4); dev = torch.device("cpu")
PK = os.environ.get("CAREPD_PKL", os.path.join(HERE, "..", "..", "..", "data", "care-pd", "Canonicalized_SMPL_pickles"))
REPO = os.environ.get("CAREPD_REPO", "CARE-PD")                       # git clone of TaatiTeam/CARE-PD at commit 9bc22b0
WMB = os.environ.get("MOTIONBERT_WEIGHTS", "latest_epoch.bin")         # walterzhu/MotionBERT MB_release
OUT = os.path.join(HERE, "work"); os.makedirs(OUT, exist_ok=True)
NS = {"PD-GaM": 300, "BMCLab": 200, "T-SDU-PD": 150, "3DGait": 90}
L = 90


def sample(W):
    rng = np.random.default_rng(0); keep = []
    for c, n in NS.items():
        idx = [i for i, w in enumerate(W) if w["cohort"] == c]
        keep += sorted(rng.choice(idx, size=min(n, len(idx)), replace=False).tolist())
    S = [W[i] for i in keep]
    split = {}
    for c in NS:
        subs = sorted({w["subject"] for w in S if w["cohort"] == c}); r = np.random.default_rng(0); r.shuffle(subs)
        k = int(round(len(subs) * 2 / 3))
        for s in subs[:k]: split[(c, s)] = "train"
        for s in subs[k:]: split[(c, s)] = "test"
    for w in S:
        w["split"] = split[(w["cohort"], w["subject"])]; w["seq"] = w["phases"][0]
    return S


def up60(X):
    t = np.arange(0, len(X) - 1 + 1e-9, 0.5); i0 = np.floor(t).astype(int); i1 = np.minimum(i0 + 1, len(X) - 1)
    a = (t - i0)[:, None, None]; return X[i0] * (1 - a) + X[i1] * a


def frontal_ortho(X):
    return np.stack([-X[..., 0], -X[..., 1]], -1)


def frontal_persp(X, rng, noise=0.01):
    zc = X[-1, 0, 2] + 2.0; f = 1000.0
    d = np.maximum(zc - X[..., 2], 0.5)
    xy = np.stack([-f * X[..., 0] / d, -f * (X[..., 1] - 1.2) / d], -1)
    h = xy[..., 1].max(1) - xy[..., 1].min(1)
    return xy + rng.normal(0, 1, xy.shape) * (noise * h)[:, None, None]


def clips2d(xy):
    X, M = [], []
    for cl, m in zip(*D.clips_of(xy.astype(np.float32), L)):
        x = D.crop_scale(cl, m); conf = np.repeat(m[:, None, None], 17, 1)
        X.append(np.concatenate([x, conf], -1)[None]); M.append(m)
    return X, M


def inputs(w, cond, rng):
    """-> list of (view_tag, X list, M list). view_tag 'own:v' = use only head v; 'both' = average both heads."""
    s = w["seq"]
    if cond == "C0":
        return [(f"own:{v}",) + clips2d(D.view_2d(s, v)) for v in D.MODEL_CFG["motionbert"]["views"]]
    if cond == "C1":
        return [(f"own:{v}",) + clips2d(D.view_2d(up60(s), v)) for v in D.MODEL_CFG["motionbert"]["views"]]
    if cond == "C2":
        return [("both",) + clips2d(frontal_ortho(s))]
    seg = s[:120]
    if cond == "C3":
        return [("both",) + clips2d(frontal_persp(seg, rng))]
    if cond == "C4":
        return [("both",) + clips2d(frontal_persp(up60(seg), rng))]
    raise ValueError(cond)


def feats(enc, S, cond):
    path = os.path.join(OUT, f"feat_{cond}.npz")
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True); return z["F"], z["wi"], z["tag"]
    rng = np.random.default_rng(1); Xs, Ms, wi, tag = [], [], [], []
    for i, w in enumerate(S):
        if cond != "C0" and w["split"] != "test":
            continue
        for t, X, M in inputs(w, cond, rng):
            Xs += X; Ms += M; wi += [i] * len(X); tag += [t] * len(X)
    t0 = time.time()
    F = D.extract_features(enc, "motionbert", np.stack(Xs).astype(np.float32), np.stack(Ms).astype(np.float32), dev, batch=16)[:, 0]
    print(f"[{cond}] {len(Xs)} clips {time.time() - t0:.0f}s", flush=True)
    np.savez(path, F=F, wi=np.array(wi), tag=np.array(tag)); return F, np.array(wi), np.array(tag)


def main():
    conds = sys.argv[1].split(",") if len(sys.argv) > 1 else ["C0", "C1", "C2", "C3", "C4"]
    W = D.load_walks(lambda c: os.path.join(PK, f"{c}_canonical.pkl"), safe_load, fk)
    S = sample(W)
    print("walks", len(S), "test", sum(w["split"] == "test" for w in S), flush=True)
    enc, _ = D.load_encoder("motionbert", REPO, WMB, dev)
    for c in conds:
        feats(enc, S, c)


if __name__ == "__main__":
    main()
