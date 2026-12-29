"""Apply the frozen public encoders (MotionBERT, POTR) + the heads exported by the Kaggle notebook to new videos
(e.g. a held-out clinical cohort), on a CPU, inside the lab. Writes one predicted UPDRS 3.10 score per walk
(expected value of the 4-class probabilities) as pred_motionbert / pred_potr / pred_motionagformer columns for pd_only_check.py.

Inputs (from lab_confirm/video_to_walks.py): <walks_dir>/<walk_id>.npy (T,33,3) MediaPipe world landmarks and
<walk_id>_img.npy (T,33,2) normalised image landmarks; <meta_rows.csv> with walk_id, fps, width, height.
Needs: torch, the CARE-PD repository (git clone, commit 9bc22b0) for the model code, MotionBERT MB_release weights
(Hugging Face walterzhu/MotionBERT, checkpoint/pretrain/MB_release/latest_epoch.bin), the POTR NTU checkpoint from
the CARE-PD checkpoint bundle, and heads_motionbert.npz / heads_potr.npz from the notebook output.

Differences from the public benchmark, decided before any clinical data was seen:
 - MotionBERT sees the real camera view (frontal phone video, perspective) instead of CARE-PD's orthographic
   backright / side_right projections; both view heads are applied to the same 2D input and their logits averaged.
   Frontal views were not in training, so accuracy may drop; the speed-shortcut question does not need accuracy.
 - POTR sees MediaPipe world landmarks (hip-centred; depth estimated from one camera), mapped to H36M-17, z-scored
   with the new cohort's own statistics (as CARE-PD does per dataset).
 - MediaPipe -> H36M-17: pelvis = mid-hip, spine = mid(pelvis, thorax), thorax = mid-shoulder, neck = nose,
   head = mid-ear; limbs one to one.
Correction 2026-12-28 (after the first CNUH run, see research/trackB_paper/posthoc_transfer/PLAN.md): walks are now
resampled to 30 fps before clipping, as in CARE-PD and the Kaggle run (the first run fed 59-60 fps clips). Use
--fps_mode native to reproduce the first run.
Usage: python -I apply_encoders_lab.py --walks_dir D --meta D/meta_rows.csv --repo CARE-PD --heads_dir H
        --w_motionbert latest_epoch.bin [--w_potr potr_ntu.pt] --out preds.csv"""
import os, sys, csv, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from carepd_deep import (MODEL_CFG, clips_of, crop_scale, load_encoder, extract_features, softmax, resample_30)  # noqa: E402

MP2H36M = [[23, 24], [24], [26], [28], [23], [25], [27], None, [11, 12], [0], [7, 8],
           [11], [13], [15], [12], [14], [16]]


def to_h36m(X):
    """X (T,33,C) -> (T,17,C)."""
    out = np.zeros((len(X), 17, X.shape[-1]))
    for j, idx in enumerate(MP2H36M):
        if idx is not None:
            out[:, j] = X[:, idx].mean(1)
    out[:, 7] = (out[:, 0] + out[:, 8]) / 2
    return out


def phases(seq, fps, mode):
    return [seq] if mode == "native" else resample_30(seq, fps)


def motionbert_clips(img, w, h, fps=30.0, mode="resample30", model="motionbert"):
    """2D clips for MotionBERT (90 frames) or MotionAGFormer (81 frames); same preprocessing in CARE-PD."""
    X, M = [], []
    for ph in phases(to_h36m(img[..., :2] * np.array([w, h])), fps, mode):
        for cl, m in zip(*clips_of(ph, MODEL_CFG[model]["clip"])):
            x = crop_scale(cl, m); conf = np.repeat(m[:, None, None], 17, 1)
            X.append(np.concatenate([x, conf], -1)[:, MODEL_CFG[model]["joints"]][None]); M.append(m)   # joint order as in CARE-PD
    return X, M


def potr_seqs(worlds):
    """world landmarks (MediaPipe: y down) -> y-up H36M-17, root-centred, z-scored over all walks given."""
    S = [to_h36m(W * np.array([1.0, -1.0, -1.0])) for W in worlds]
    S = [s - s[:, :1] for s in S]; A = np.concatenate(S); mu, sd = A.mean(0), A.std(0); sd[sd < 1e-4] = 1
    return [((s - mu) / sd)[:, MODEL_CFG["potr"]["joints"]] for s in S]


def head_apply(F, Wt, b):
    """Linear head in torch, not numpy: on Windows Anaconda, numpy's MKL matrix product loads a second OpenMP
    runtime next to torch's and the process stops (OMP Error #15). Same arithmetic in float32."""
    import torch
    with torch.no_grad():
        return (torch.from_numpy(np.ascontiguousarray(F, dtype=np.float32)) @ torch.from_numpy(np.asarray(Wt, np.float32)).T
                + torch.from_numpy(np.asarray(b, np.float32))).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--walks_dir", required=True); ap.add_argument("--meta", required=True); ap.add_argument("--repo", required=True)
    ap.add_argument("--heads_dir", required=True); ap.add_argument("--w_motionbert", default=""); ap.add_argument("--w_potr", default=""); ap.add_argument("--w_motionagformer", default="")
    ap.add_argument("--out", required=True); ap.add_argument("--allow_random", action="store_true")
    ap.add_argument("--fps_mode", default="resample30", choices=["resample30", "native"])
    a = ap.parse_args()
    import torch
    dev = torch.device("cpu"); meta = list(csv.DictReader(open(a.meta)))
    preds = {m["walk_id"]: {} for m in meta}
    for name2d, wpath in (("motionbert", a.w_motionbert), ("motionagformer", a.w_motionagformer)):
        hp = os.path.join(a.heads_dir, f"heads_{name2d}.npz")
        if not (wpath or (a.allow_random and os.path.exists(hp))):
            continue
        H = np.load(hp)
        enc, _ = load_encoder(name2d, a.repo, wpath, dev, allow_random=a.allow_random)
        for m in meta:
            img = np.load(os.path.join(a.walks_dir, m["walk_id"] + "_img.npy"))
            X, M = motionbert_clips(img, float(m["width"]), float(m["height"]), float(m["fps"]), a.fps_mode, name2d)
            F = extract_features(enc, name2d, np.stack(X).astype(np.float32), np.stack(M).astype(np.float32), dev, batch=4)
            lg = np.mean([head_apply(F[:, 0], H[f"W_{v}"], H[f"b_{v}"]) for v in MODEL_CFG[name2d]["views"]], 0)
            preds[m["walk_id"]][f"pred_{name2d}"] = float((softmax(lg.mean(0, keepdims=True))[0] * np.arange(4)).sum())
    if a.w_potr or a.allow_random:
        H = np.load(os.path.join(a.heads_dir, "heads_potr.npz"))
        enc, _ = load_encoder("potr", a.repo, a.w_potr, dev, allow_random=a.allow_random)
        raw = [phases(np.load(os.path.join(a.walks_dir, m["walk_id"] + ".npy")), float(m["fps"]), a.fps_mode) for m in meta]
        flat = potr_seqs([p for ph in raw for p in ph]); k = 0; seqs = []
        for ph in raw:
            seqs.append(flat[k:k + len(ph)]); k += len(ph)
        for m, sl in zip(meta, seqs):
            cs, ms = [], []
            for s_ in sl:
                c_, m_ = clips_of(s_, MODEL_CFG["potr"]["clip"]); cs += c_; ms += m_
            X = np.stack([(c * mm[:, None, None])[None] for c, mm in zip(cs, ms)]).astype(np.float32)
            F = extract_features(enc, "potr", X, np.stack(ms).astype(np.float32), dev, batch=4)
            lg = head_apply(F[:, 0], H["W_3d"], H["b_3d"])
            preds[m["walk_id"]]["pred_potr"] = float((softmax(lg.mean(0, keepdims=True))[0] * np.arange(4)).sum())
    cols = sorted({k for v in preds.values() for k in v})
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["walk_id"] + cols)
        for wid, v in preds.items():
            w.writerow([wid] + [round(v.get(c, np.nan), 4) for c in cols])
    print("wrote", a.out, cols, "fps_mode", a.fps_mode)


if __name__ == "__main__":
    main()
