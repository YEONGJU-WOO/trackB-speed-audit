"""CARE-PD public benchmark encoders (MotionBERT, POTR, MotionAGFormer) -> per-walk class probabilities.

Follows the CARE-PD benchmark code (TaatiTeam/CARE-PD, commit 9bc22b0) where it matters:
frozen pretrained encoder + linear classifier ("classifier_only", the repo default),
MotionBERT on orthographic 2D views (backright, side_right, 90-frame clips, crop_scale,
confidence channel = 1, logits of the two views averaged), MotionAGFormer-S on the same 2D views
(81-frame clips, the same preprocessing class as MotionBERT in CARE-PD, mirrored joint order as CARE-PD feeds it),
POTR on root-centred 3D
(80-frame clips, z-score per cohort, mirrored joint order), best hyper-parameters from the
repo's configs/best_configs_augmented, losses FocalLoss / weighted CE, AdamW + StepLR(0.99).

Known differences (all written into the output's "deviations" field):
 - 3D joints come from forward kinematics of the public SMPL poses with an approximate rest
   skeleton (no SMPL model file), mapped to the 17 H36M joints; CARE-PD regresses H36M joints
   from the SMPL mesh with the licensed SMPL model.
 - Augmented copies (mirror p=.5, rotation +-10 deg) are precomputed N_AUG times and one copy is
   drawn per clip per epoch (CARE-PD's "precomputed_transforms" option); no axis masking.
 - PD-GaM (25 fps) is resampled to 30 fps; BMCLab (150 fps) gives 5 phase-shifted 30 fps copies
   (as CARE-PD's preprocessing); walk-level probabilities average the logits of all clips,
   phases and views of the walk.
 - z-score statistics for POTR are computed per cohort on all walks (label-free), as in CARE-PD.

Usage (CPU smoke): python -I carepd_deep.py --smoke --pkl_dir <dir> --folds_dir <dir> --out <dir>
"""
import os, sys, json, math, time, argparse
import numpy as np

# ----------------------------------------------------------------------------- constants
COH = ["BMCLab", "PD-GaM", "T-SDU-PD", "3DGait"]
DS_TAG = {"BMCLab": "BMCLABS", "PD-GaM": "PDGAM", "T-SDU-PD": "TRI_PD", "3DGait": "3DGAIT"}
SIXFOLD = {c: f"{c}_6fold_participants.pkl" for c in COH}
LOSO = {"BMCLab": "BMCLab_23fold_participants.pkl", "PD-GaM": "PD-GaM_30fold_participants.pkl",
        "T-SDU-PD": "T-SDU-PD_14fold_participants.pkl", "3DGait": "3DGait_43fold_participants.pkl"}
CAREPD_COMMIT = "9bc22b0258b15369cd8b62f2de20c70b3754349f"
# SMPL-24 -> H36M-17 (approximate; H36M order: pelvis, R hip/knee/ankle, L hip/knee/ankle,
# spine, thorax, neck/nose, head, L shoulder/elbow/wrist, R shoulder/elbow/wrist)
H36M_FROM_SMPL = [
    [0], [2], [5], [8], [1], [4], [7], [3, 6], [12], [12, 15], [15],
    [16], [18], [20], [17], [19], [21]]
HEAD_UP = 0.10                                        # head top above SMPL head joint (m)
MAJOR = list(range(17))
MAJOR_MIRRORED = [0, 4, 5, 6, 1, 2, 3, 7, 8, 9, 10, 14, 15, 16, 11, 12, 13]
LEFT, RIGHT = [4, 5, 6, 11, 12, 13], [1, 2, 3, 14, 15, 16]   # H36M order
MODEL_CFG = {
    "motionbert": dict(clip=90, views=["backright", "side_right"], joints=MAJOR, dim_in=3),
    "potr": dict(clip=80, views=["3d"], joints=MAJOR_MIRRORED, dim_in=3),
    "motionagformer": dict(clip=81, views=["backright", "side_right"], joints=MAJOR_MIRRORED, dim_in=3),  # mirrored as in CARE-PD const.py
}
TWO_D = ("motionbert", "motionagformer")


# ----------------------------------------------------------------------------- geometry
def smpl_to_h36m(P):
    """P (T,24,3) y-up -> (T,17,3)."""
    out = np.stack([P[:, idx].mean(1) for idx in H36M_FROM_SMPL], 1)
    out[:, 10, 1] += HEAD_UP
    return out


def resample_30(X, fps):
    """-> list of 30 fps arrays (BMCLab 150 fps gives 5 phase copies)."""
    if abs(fps - 30) < 1e-6:
        return [X]
    r = fps / 30.0
    if abs(r - round(r)) < 1e-6 and r > 1:
        k = int(round(r)); return [X[p::k] for p in range(k)]
    T = len(X); n = int(np.floor((T - 1) / r)) + 1; t = np.arange(n) * r
    i0 = np.floor(t).astype(int); i1 = np.minimum(i0 + 1, T - 1); w = (t - i0)[:, None, None]
    return [X[i0] * (1 - w) + X[i1] * w]


def yrot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def face_z(X, correct_curve=False):
    """Rotate about y so the first-frame facing direction is +z; floor at y=0; optional
    curved-walk correction (CARE-PD does it for T-SDU-PD and PD-GaM)."""
    X = X - np.array([X[0, 0, 0], 0, X[0, 0, 2]])
    across = (X[0, 1] - X[0, 4]) + (X[0, 14] - X[0, 11])        # right - left
    fwd = np.cross(np.array([0, 1.0, 0]), across); fwd[1] = 0
    ang = np.arctan2(fwd[0], fwd[2]); X = X @ yrot(-ang).T
    if correct_curve:
        d = X[len(X) // 2, 0] - X[0, 0]; d[1] = 0
        if np.linalg.norm(d) > 1e-3:
            X = X @ yrot(-np.arctan2(d[0], d[2])).T
    X[..., 1] -= X[..., 1].min()
    return X


def view_2d(X, view):
    """Orthographic camera projection as in CARE-PD smpl2h36m (R = diag(-1,-1,1))."""
    if view == "backright":
        Y = X @ yrot(np.deg2rad(40)).T
    elif view == "side_right":
        Y = X @ yrot(np.deg2rad(-90)).T                          # +z facing -> -x facing
    else:
        raise ValueError(view)
    return np.stack([-Y[..., 0], -Y[..., 1]], -1)


def clips_of(seq, L):
    """non-overlapping clips (stride = L); short walks zero-padded with a mask."""
    T = len(seq)
    if T < L:
        pad = np.zeros((L - T,) + seq.shape[1:], seq.dtype)
        return [np.concatenate([seq, pad])], [np.r_[np.ones(T), np.zeros(L - T)]]
    cs, ms = [], []
    for s in range(0, T - L + 1, L):
        cs.append(seq[s:s + L]); ms.append(np.ones(L))
    return cs, ms


def crop_scale(xy, mask):
    """CARE-PD crop_scale on 2D: square box over valid frames -> [-1, 1]."""
    v = xy[mask > 0].reshape(-1, 2)
    if len(v) < 4:
        return np.zeros_like(xy)
    lo, hi = v.min(0), v.max(0); scale = max(hi - lo)
    if scale == 0:
        return np.zeros_like(xy)
    st = (lo + hi - scale) / 2
    out = ((xy - st) / scale - 0.5) * 2
    out[mask == 0] = 0
    return np.clip(out, -1, 1)


def augment(seq, rng, kind):
    """seq: 2D (T,17,2) or 3D (T,17,3). Mirror (p=.5, swap L/R) + rotation +-10 deg."""
    s = seq.copy()
    if rng.random() < 0.5:
        s[..., 0] *= -1; s[:, LEFT + RIGHT] = s[:, RIGHT + LEFT]
    if rng.random() < 0.5:
        a = np.deg2rad(rng.uniform(-10, 10))
        if kind == "2d":
            R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); s = s @ R
        else:
            s = s @ yrot(a).T
    return s


# ----------------------------------------------------------------------------- data
def load_walks(pkl_path_fn, safe_load, fk, cohorts=COH, max_walks=None):
    """-> list of dicts: cohort, subject, walk, y, med, phases (list of (T,17,3) 30 fps, faced +z)."""
    W = []
    for c in cohorts:
        data = safe_load(pkl_path_fn(c)); n = 0
        for sid, ws in data.items():
            for wid, w in ws.items():
                y = w.get("UPDRS_GAIT")
                if y is None:
                    continue
                fps = float(w.get("fps") or 30)
                P = fk(np.asarray(w["pose"]), None if w.get("trans") is None else np.asarray(w["trans"]))
                H = smpl_to_h36m(P).astype(np.float32)
                phases = [face_z(h, correct_curve=c in ("T-SDU-PD", "PD-GaM")).astype(np.float32)
                          for h in resample_30(H, fps)]
                W.append(dict(cohort=c, subject=str(sid), walk=str(wid), y=int(y),
                              med=w.get("medication"), phases=phases))
                n += 1
                if max_walks and n >= max_walks:
                    break
            if max_walks and n >= max_walks:
                break
        print(f"[data] {c}: {n} labelled walks", flush=True)
    return W


def build_clips(W, model, n_aug, seed=0):
    """-> X (N, A+1, L, 17, C) float32, M (N, L), walk index per clip, view index per clip."""
    cfg = MODEL_CFG[model]; L = cfg["clip"]; rng = np.random.default_rng(seed)
    if model == "potr":                       # per-cohort z-score of root-centred poses
        stats = {}
        for c in set(w["cohort"] for w in W):
            A = np.concatenate([p - p[:, :1] for w in W if w["cohort"] == c for p in w["phases"]])
            sd = A.std(0); sd[sd < 1e-4] = 1; stats[c] = (A.mean(0), sd)
    Xs, Ms, widx, vidx = [], [], [], []
    for i, w in enumerate(W):
        for p in w["phases"]:
            for vi, v in enumerate(cfg["views"]):
                if model == "potr":
                    mu, sd = stats[w["cohort"]]; seq = ((p - p[:, :1]) - mu) / sd
                    cs, ms = clips_of(seq, L)
                    for cl, m in zip(cs, ms):
                        cl = cl * m[:, None, None]
                        copies = [cl] + [augment(cl, rng, "3d") * m[:, None, None] for _ in range(n_aug)]
                        Xs.append(np.stack([c_[:, cfg["joints"]] for c_ in copies]).astype(np.float32))
                        Ms.append(m); widx.append(i); vidx.append(vi)
                else:
                    seq = view_2d(p, v)
                    cs, ms = clips_of(seq, L)
                    for cl, m in zip(cs, ms):
                        copies = [cl] + [augment(cl, rng, "2d") for _ in range(n_aug)]
                        out = []
                        for c_ in copies:
                            xy = crop_scale(c_, m)
                            conf = np.repeat(m[:, None, None], 17, 1)
                            out.append(np.concatenate([xy, conf], -1)[:, cfg["joints"]])
                        Xs.append(np.stack(out).astype(np.float32)); Ms.append(m); widx.append(i); vidx.append(vi)
    return np.stack(Xs), np.stack(Ms).astype(np.float32), np.array(widx), np.array(vidx)


# ----------------------------------------------------------------------------- encoders
def load_encoder(model, repo_dir, weight_path, device, allow_random=False):
    import torch, torch.nn as nn
    from functools import partial
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    if model == "motionbert":
        from model.motionbert.DSTformer import DSTformer
        enc = DSTformer(dim_in=3, dim_out=3, dim_feat=512, dim_rep=512, depth=5, num_heads=8, mlp_ratio=2,
                        norm_layer=partial(nn.LayerNorm, eps=1e-6), maxlen=243, num_joints=17)
        key = "model_pos"
    elif model == "motionagformer":                 # MotionAGFormer-S, CARE-PD configs/generate_config_motionagformer.py
        from model.motionagformer.MotionAGFormer import MotionAGFormer
        enc = MotionAGFormer(n_layers=26, dim_in=3, dim_feat=64, dim_rep=512, dim_out=3, mlp_ratio=4, act_layer=nn.GELU,
                             attn_drop=0.0, drop=0.0, drop_path=0.0, use_layer_scale=True, layer_scale_init_value=1e-5,
                             use_adaptive_fusion=True, num_heads=8, qkv_bias=False, qkv_scale=None, hierarchical=False,
                             num_joints=17, use_temporal_similarity=True, temporal_connection_len=1, use_tcn=False,
                             graph_only=False, neighbour_num=2, n_frames=81)
        key = "model"
    else:
        from model.potr import PoseTransformer, PoseEncoderDecoder
        p = dict(source_seq_len=80, model_dim=128, n_joints=17, input_dim=51, pose_dim=51, num_encoder_layers=4,
                 num_heads=4, dim_ffn=2048, init_fn="xavier_init", pose_embedding_type="gcn_enc", pos_enc_alpha=10,
                 pos_enc_beta=500, pose_format=None, dropout=0.3)
        fn, _ = PoseEncoderDecoder.select_pose_encoder_decoder_fn(p)
        enc = PoseTransformer.model_factory(p, fn); key = None
    loaded = "random-init"
    if weight_path and os.path.exists(weight_path):
        ck = torch.load(weight_path, map_location="cpu", weights_only=False)
        sd = ck[key] if key else (ck.get("state_dict", ck) if isinstance(ck, dict) else ck)
        sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
        own = enc.state_dict(); match = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        own.update(match); enc.load_state_dict(own)
        print(f"[enc] {model}: loaded {len(match)}/{len(own)} tensors from {os.path.basename(weight_path)}", flush=True)
        if len(match) < 0.9 * len(own):
            raise RuntimeError(f"{model}: only {len(match)} of {len(own)} tensors matched the checkpoint")
        loaded = os.path.basename(weight_path)
    elif not allow_random:
        raise FileNotFoundError(f"{model} weights not found at {weight_path}")
    enc.eval().to(device)
    for q in enc.parameters():
        q.requires_grad = False
    return enc, loaded


def extract_features(enc, model, X, M, device, batch=64, amp=True):
    """X (N, A+1, L, 17, C) -> F (N, A+1, D) float16; masked time mean as in CARE-PD's heads."""
    import torch
    N, A1 = X.shape[:2]; out = None; t0 = time.time()
    use_amp = amp and device.type == "cuda"
    with torch.no_grad():
        for s in range(0, N, batch):
            xb = torch.from_numpy(X[s:s + batch]).to(device).flatten(0, 1)          # (b*A1, L, 17, C)
            mb = torch.from_numpy(M[s:s + batch]).to(device).repeat_interleave(A1, 0)  # (b*A1, L)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                if model in TWO_D:
                    f = enc(xb, return_rep=True).float()                             # (B,L,17,512)
                    w = mb[:, :, None, None]
                    f = (f * w).sum(1) / w.sum(1).clamp(min=1e-6)                      # (B,17,512)
                    f = f.reshape(len(f), -1)
                else:
                    f = enc(xb.flatten(2)).float()                                    # (L,B,128)
                    w = mb.t()[:, :, None]
                    f = (f * w).sum(0) / w.sum(0).clamp(min=1e-6)                      # (B,128)
            f = f.reshape(-1, A1, f.shape[-1]).cpu().numpy().astype(np.float16)
            if out is None:
                out = np.zeros((N, A1, f.shape[-1]), np.float16)
            out[s:s + len(f)] = f
            if s == 0 or (s // batch) % 50 == 0:
                print(f"[feat] {model} {s + len(f)}/{N} clips, {time.time() - t0:.0f}s", flush=True)
    return out


# ----------------------------------------------------------------------------- heads
def best_params(repo_dir, model, cohort, view, lodo=False):
    tag = DS_TAG[cohort]
    if model == "potr":
        name = f"POTR_{tag}" + ("_LODO" if lodo else "")
    else:
        name = f"{model}_{tag}_{'sideright' if view == 'side_right' else view}" + ("_LODO" if lodo else "")
    p = os.path.join(repo_dir, "configs", "best_configs_augmented", "LODO" if lodo else "Hypertune", name, "0", "best_params.json")
    return json.load(open(p)), name


class FocalLoss:
    def __init__(self, alpha, gamma):
        self.alpha, self.gamma = alpha, gamma

    def __call__(self, logits, y):
        import torch.nn.functional as Fn
        ce = Fn.cross_entropy(logits, y, reduction="none"); pt = (-ce).exp()
        return (self.alpha * (1 - pt) ** self.gamma * ce).mean()


def train_head(F, y, hp, device, n_classes, seed=0, epochs_override=None):
    """F (n, A+1, D) float16, y (n,) -> torch Linear head trained as CARE-PD (one random copy per clip per epoch)."""
    import torch, torch.nn as nn
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    head = nn.Linear(F.shape[-1], n_classes).to(device)
    cnt = np.bincount(y, minlength=n_classes).astype(float)
    if hp["criterion"] == "FocalLoss":
        crit = FocalLoss(hp.get("alpha", 1), hp.get("gamma", 2))
    else:                                                      # WCELoss: inverse-frequency, normalised
        w = np.where(cnt > 0, 1.0 / np.maximum(cnt / cnt.sum(), 1e-12), 0); w = w / w.sum()
        crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device))
    opt_cls = {"AdamW": torch.optim.AdamW, "RMSprop": torch.optim.RMSprop}.get(hp["optimizer"], torch.optim.AdamW)
    opt = opt_cls(head.parameters(), lr=hp["lr"], weight_decay=hp.get("weight_decay", 0))
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.99)
    Ft = torch.from_numpy(F).to(device); yt = torch.from_numpy(y.astype(np.int64)).to(device)
    n, A1 = F.shape[:2]; bs = int(hp["batch_size"]); E = int(epochs_override or hp["epochs"])
    for ep in range(E):
        perm = rng.permutation(n); pick = rng.integers(0, A1, n)
        for s in range(0, n, bs):
            idx = perm[s:s + bs]; xb = Ft[idx, pick[idx]].float()
            loss = crit(head(xb), yt[idx])
            if hp.get("lambda_l1", 0):
                loss = loss + hp["lambda_l1"] * head.weight.abs().sum()
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step()
    return head


def head_logits(head, F, device):
    import torch
    with torch.no_grad():
        return head(torch.from_numpy(F[:, 0]).to(device).float()).cpu().numpy()   # un-augmented copy


def export_heads(model, W, F, widx, vidx, repo_dir, device, out_path, epochs_override=None):
    """Final linear heads trained on all walks of the 4 cohorts (one per view), for applying the frozen encoder to new
    data (e.g. a held-out clinical cohort). Hyper-parameters: CARE-PD's tuned values for BMCLab, its tuning dataset."""
    y = np.array([w["y"] for w in W])[widx]; arrs = {}
    for vi, v in enumerate(MODEL_CFG[model]["views"]):
        hp, name = best_params(repo_dir, model, "BMCLab", v, False); m = vidx == vi
        head = train_head(F[m], y[m], hp, device, 4, epochs_override=epochs_override)
        arrs[f"W_{v}"] = head.weight.detach().cpu().numpy(); arrs[f"b_{v}"] = head.bias.detach().cpu().numpy()
        arrs[f"cfg_{v}"] = np.array(name)
    np.savez(out_path, **arrs)
    return list(arrs)


# ----------------------------------------------------------------------------- protocol
def macro_f1(y, p, labels):
    f = []
    for c in labels:
        tp = np.sum((y == c) & (p == c)); fp = np.sum((y != c) & (p == c)); fn = np.sum((y == c) & (p != c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f)) if f else float("nan")


def softmax(z):
    z = z - z.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)


def run_protocol(model, W, feats, M_widx, M_vidx, folds_dir, safe_load, repo_dir, device, protocols, log,
                 epochs_override=None):
    """feats: dict view_index -> (N, A+1, D) for clips (shared clip index arrays). Returns rows."""
    cfg = MODEL_CFG[model]; rows = []; walk_coh = np.array([w["cohort"] for w in W])
    walk_sub = np.array([w["subject"] for w in W]); y_walk = np.array([w["y"] for w in W])
    clip_y = y_walk[M_widx]

    def fit_predict(train_w, test_w, cohort_for_hp, lodo):
        """train on walks train_w, return per-walk mean logits (over clips, phases, views) on test_w."""
        logits_by_view = []
        n_cls = 4 if (y_walk[train_w] == 3).any() else 3
        for vi, v in enumerate(cfg["views"]):
            hp, name = best_params(repo_dir, model, cohort_for_hp, v, lodo)
            tr = np.isin(M_widx, train_w) & (M_vidx == vi); te = np.isin(M_widx, test_w) & (M_vidx == vi)
            head = train_head(feats[tr], clip_y[tr], hp, device, n_cls, epochs_override=epochs_override)
            lg = head_logits(head, feats[te], device)
            if n_cls == 3:
                lg = np.concatenate([lg, np.full((len(lg), 1), -1e4)], 1)
            agg = {}
            for wi, l in zip(M_widx[te], lg):
                agg.setdefault(wi, []).append(l)
            logits_by_view.append({wi: np.mean(v_, 0) for wi, v_ in agg.items()})
            log.append(dict(cfg=name, n_train_clips=int(tr.sum()), n_test_clips=int(te.sum()), hp=hp))
        out = {}
        for wi in test_w:
            ls = [d[wi] for d in logits_by_view if wi in d]
            if ls:
                out[wi] = np.mean(ls, 0)
        return out

    for prot in protocols:
        t0 = time.time()
        if prot in ("6fold", "loso"):
            for c in COH:
                fname = (SIXFOLD if prot == "6fold" else LOSO)[c]
                folds = safe_load(os.path.join(folds_dir, fname))
                for k, f in folds.items():
                    tr_s, te_s = set(map(str, f["train"])), set(map(str, f["eval"]))
                    trw = np.where((walk_coh == c) & np.isin(walk_sub, list(tr_s)))[0]
                    tew = np.where((walk_coh == c) & np.isin(walk_sub, list(te_s)))[0]
                    if len(tew) == 0 or len(trw) == 0:
                        continue
                    for wi, lg in fit_predict(trw, tew, c, False).items():
                        rows.append(_row(model, prot, k, W[wi], lg))
                print(f"[{model}] {prot} {c} done, {time.time() - t0:.0f}s", flush=True)
        elif prot == "lodo":
            for c in COH:
                trw = np.where(walk_coh != c)[0]; tew = np.where(walk_coh == c)[0]
                for wi, lg in fit_predict(trw, tew, c, True).items():
                    rows.append(_row(model, prot, "lodo", W[wi], lg))
                print(f"[{model}] lodo {c} done, {time.time() - t0:.0f}s", flush=True)
    return rows


def finetune_protocol(model, W, X, M, widx, vidx, folds_dir, safe_load, repo_dir, weight_path, device, log, ft,
                      epochs_override=None, protocols=("6fold",)):
    """End-to-end fine-tuning (encoder + linear head) on CARE-PD's official 6-fold participant splits.
    ft: dict(lr_backbone, wd_backbone). Head settings: CARE-PD's tuned probe values for the cohort (best_params).
    Same clip copies as the frozen run; one random copy per clip per epoch; test on the un-augmented copy."""
    import torch, torch.nn as nn
    cfg = MODEL_CFG[model]; rows = []; walk_coh = np.array([w["cohort"] for w in W])
    walk_sub = np.array([w["subject"] for w in W]); y_walk = np.array([w["y"] for w in W]); clip_y = y_walk[widx]
    use_amp = device.type == "cuda"

    def feats(enc, xb, mb):
        if model in TWO_D:
            f = enc(xb, return_rep=True).float(); w_ = mb[:, :, None, None]
            return ((f * w_).sum(1) / w_.sum(1).clamp(min=1e-6)).reshape(len(xb), -1)
        f = enc(xb.flatten(2)).float(); w_ = mb.t()[:, :, None]
        return (f * w_).sum(0) / w_.sum(0).clamp(min=1e-6)

    def fit_predict(train_w, test_w, cohort):
        out_by_view = []
        n_cls = 4 if (y_walk[train_w] == 3).any() else 3
        for vi, v in enumerate(cfg["views"]):
            hp, name = best_params(repo_dir, model, cohort, v, False)
            tr = np.where(np.isin(widx, train_w) & (vidx == vi))[0]; te = np.where(np.isin(widx, test_w) & (vidx == vi))[0]
            torch.manual_seed(0); rng = np.random.default_rng(0)
            enc, _ = load_encoder(model, repo_dir, weight_path, device, allow_random=epochs_override is not None)
            for q in enc.parameters():
                q.requires_grad = True
            with torch.no_grad():
                dim = feats(enc.eval(), torch.from_numpy(X[tr[:2], 0]).to(device), torch.from_numpy(M[tr[:2]]).to(device)).shape[-1]
            head = nn.Linear(dim, n_cls).to(device)
            cnt = np.bincount(clip_y[tr], minlength=n_cls).astype(float)
            wts = np.where(cnt > 0, 1.0 / np.maximum(cnt / cnt.sum(), 1e-12), 0); wts = wts / wts.sum()
            crit = (FocalLoss(hp.get("alpha", 1), hp.get("gamma", 2)) if hp["criterion"] == "FocalLoss"
                    else nn.CrossEntropyLoss(weight=torch.tensor(wts, dtype=torch.float32, device=device)))
            opt = torch.optim.AdamW([{"params": enc.parameters(), "lr": ft["lr_backbone"], "weight_decay": ft["wd_backbone"]},
                                     {"params": head.parameters(), "lr": hp["lr"], "weight_decay": hp.get("weight_decay", 0)}])
            sch = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.99)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
            bs = int(hp["batch_size"]); E = int(epochs_override or hp["epochs"]); A1 = X.shape[1]; t0 = time.time()
            for ep in range(E):
                enc.train(); head.train(); perm = rng.permutation(len(tr)); pick = rng.integers(0, A1, len(tr))
                for s in range(0, len(tr), bs):
                    ii = perm[s:s + bs]; ci = tr[ii]
                    xb = torch.from_numpy(X[ci, pick[ii]]).to(device); mb = torch.from_numpy(M[ci]).to(device)
                    yb = torch.from_numpy(clip_y[ci].astype(np.int64)).to(device)
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                        loss = crit(head(feats(enc, xb, mb)), yb)
                    opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                sch.step()
            enc.eval(); head.eval(); lg = []
            with torch.no_grad():
                for s in range(0, len(te), 256):
                    ci = te[s:s + 256]
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                        lg.append(head(feats(enc, torch.from_numpy(X[ci, 0]).to(device), torch.from_numpy(M[ci]).to(device))).float().cpu().numpy())
            lg = np.concatenate(lg) if lg else np.zeros((0, n_cls))
            if n_cls == 3:
                lg = np.concatenate([lg, np.full((len(lg), 1), -1e4)], 1)
            agg = {}
            for wi, l in zip(widx[te], lg):
                agg.setdefault(wi, []).append(l)
            out_by_view.append({wi: np.mean(v_, 0) for wi, v_ in agg.items()})
            log.append(dict(cfg=name, finetune=ft, epochs=E, n_train_clips=int(len(tr)), n_test_clips=int(len(te)),
                            seconds=round(time.time() - t0)))
            del enc, head, opt
            if use_amp:
                torch.cuda.empty_cache()
        out = {}
        for wi in test_w:
            ls = [d[wi] for d in out_by_view if wi in d]
            if ls:
                out[wi] = np.mean(ls, 0)
        return out

    for prot in protocols:
        t0 = time.time()
        for c in COH:
            folds = safe_load(os.path.join(folds_dir, (SIXFOLD if prot == "6fold" else LOSO)[c]))
            for k, f in folds.items():
                tr_s, te_s = set(map(str, f["train"])), set(map(str, f["eval"]))
                trw = np.where((walk_coh == c) & np.isin(walk_sub, list(tr_s)))[0]
                tew = np.where((walk_coh == c) & np.isin(walk_sub, list(te_s)))[0]
                if len(tew) == 0 or len(trw) == 0:
                    continue
                for wi, lg in fit_predict(trw, tew, c).items():
                    rows.append(_row(model + "_ft", prot, k, W[wi], lg))
            print(f"[{model} fine-tune] {prot} {c} done, {time.time() - t0:.0f}s", flush=True)
    return rows


def _row(model, prot, fold, w, lg):
    p = softmax(lg[None])[0]
    return dict(model=model, protocol=prot, fold=str(fold), cohort=w["cohort"], subject=w["subject"], walk=w["walk"],
                y=w["y"], med=w["med"], p0=float(p[0]), p1=float(p[1]), p2=float(p[2]), p3=float(p[3]),
                pred=int(np.argmax(p)), expected=float(p @ np.arange(4)))


def summarize(rows):
    out = {}
    for prot in sorted(set(r["protocol"] for r in rows)):
        for c in COH:
            R = [r for r in rows if r["protocol"] == prot and r["cohort"] == c]
            if not R:
                continue
            y = np.array([r["y"] for r in R]); p = np.array([r["pred"] for r in R])
            out[f"{prot}/{c}"] = dict(n=len(R), f1_0_3=macro_f1(y, p, sorted(set(y) | set(p))),
                                      f1_0_2=macro_f1(y, p, [k for k in (0, 1, 2) if k in set(y)]),
                                      mae_expected=float(np.mean(np.abs(np.array([r["expected"] for r in R]) - y))))
    return out


# ----------------------------------------------------------------------------- CLI (CPU smoke)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl_dir", required=True); ap.add_argument("--folds_dir", required=True)
    ap.add_argument("--repo_dir", default="/tmp/carepd_src"); ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="motionbert,potr"); ap.add_argument("--weights_motionbert", default="")
    ap.add_argument("--weights_potr", default=""); ap.add_argument("--weights_motionagformer", default=""); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n_aug", type=int, default=4); ap.add_argument("--protocols", default="6fold,lodo")
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, "..", "..", "trackB_carepd"))
    from safe_pickle import safe_load
    from smpl_fk import fk
    import torch
    torch.set_num_threads(4); device = torch.device("cpu"); os.makedirs(a.out, exist_ok=True)
    W = load_walks(lambda c: os.path.join(a.pkl_dir, f"{c}_canonical.pkl"), safe_load, fk,
                   max_walks=24 if a.smoke else None)
    report = {"deviations": __doc__.split("Known differences")[1].split("Usage")[0].strip(), "models": {}}
    for model in a.models.split(","):
        t0 = time.time(); X, M, widx, vidx = build_clips(W, model, 1 if a.smoke else a.n_aug)
        print(f"[clips] {model}: {X.shape} in {time.time() - t0:.0f}s", flush=True)
        wp = {"motionbert": a.weights_motionbert, "potr": a.weights_potr, "motionagformer": a.weights_motionagformer}[model]
        enc, src = load_encoder(model, a.repo_dir, wp, device, allow_random=a.smoke)
        t0 = time.time(); F = extract_features(enc, model, X, M, device, batch=16)
        sec_per_clip = (time.time() - t0) / (X.shape[0] * X.shape[1])
        log = []
        rows = run_protocol(model, W, F, widx, vidx, a.folds_dir, safe_load, a.repo_dir, device,
                            a.protocols.split(","), log, epochs_override=2 if a.smoke else None)
        json.dump(rows, open(os.path.join(a.out, f"preds_{model}.json"), "w"))
        report["models"][model] = dict(weights=src, clips=list(X.shape), cpu_sec_per_clip_copy=sec_per_clip,
                                       summary=summarize(rows), head_runs=len(log))
        print(json.dumps(report["models"][model]["summary"], indent=1), flush=True)
    json.dump(report, open(os.path.join(a.out, "deep_report.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
