"""Lab-data confirmation of the ERP-Concept "speed-ambiguous diagnosis" leads (standalone, numpy only).

PRE-REGISTRATION (fixed 2026-12-18, before any lab data was seen; do not edit after looking at results).
Origin: exploratory DNE results, RESULT.md section 12 (CARE-PD project). This script tests them on new data.
Unit = person (mean over that person's walks). Groups from meta.csv column `group`: PD, HC, OTHER.

Features (computed per walk, then averaged per person)
  ka_plv              knee-ankle phase-locking value, IEEE Access ERP definition (Woo & Jeong 2025):
                      sagittal joint angles; Hampel + Savitzky-Golay on coordinates; resample to 30 fps;
                      per-walk IQR then min-max scaling to [-1, 1]; phase = atan2(angle, velocity);
                      PLV = |mean exp(i * (phase_knee - phase_ankle))|; mean of left and right.
  trunk_pelvis_relph  mean |relative phase| (deg) of thorax yaw vs pelvis yaw, Hilbert phase after a
                      0.3-3 Hz band-pass, at the native frame rate.
  speed               meta.csv `speed` if given for every walk; otherwise pelvis forward speed / leg length (1/s).
  Secondary, reported only: ka_jitter, hk_jitter, hk_plv.

H1  PD vs HC where speeds overlap.
    Zone = people whose mean speed is in [max of the two group minima, min of the two group maxima].
    Primary score: ka_plv, higher = PD.  Needs >= 8 PD and >= 8 HC in the zone, else "not testable".
    PASS       : AUC 95% CI lower bound > 0.5 AND one-sided label-permutation p < 0.05.
    STRONG PASS: PASS AND the 95% CI of AUC(ka_plv) - AUC(speed, slower = PD) has lower bound > 0.
H2  PD vs OTHER, speed-matched pairs (greedy nearest neighbour on mean speed, caliper 0.10 speed units,
    each person used once). Primary: trunk_pelvis_relph, PD - OTHER.  Needs >= 10 pairs.
    PASS: mean difference > 0 AND two-sided sign-flip p < 0.05.
    Secondary (reported): ka_plv AUC PD vs OTHER (higher = PD) and ka_plv pair difference.
H3  Deferral, PD vs HC, all people. Stage 1: speed-only L2 logistic, leave-one-person-out probability p1.
    Ambiguous if 0.2 < p1 < 0.8. Stage 2: for ambiguous people, p2 from speed + ka_plv logistic fitted on
    everyone else; final = p2 if ambiguous else p1. Needs >= 6 ambiguous people.
    PASS: 95% CI of AUC(final) - AUC(p1) lower bound > 0 AND p < 0.05 against a null that shuffles ka_plv
    across people (1000 times). Accuracy at 0.5 is reported, overall and within the ambiguous group.
CIs: stratified bootstrap over people, 5000 resamples. Permutations: 20000 (H1, H2). Seed 0.
No multiplicity correction across H1-H3: each is a separate pre-specified confirmation of one lead.
Decisions the user must fix BEFORE running and record next to the output: which walks go in meta.csv
(e.g. OFF-medication only), the joint layout, and the up axis.

Input
  <data_dir>/meta.csv  columns: walk_id, subject, group (PD/HC/OTHER), fps, [speed]
  <data_dir>/walks/<walk_id>.npy  float array (T, K, 3) of 3D joint positions, one walk (straight walking).
  --layout smpl24 | mediapipe33 | <json file mapping our names to column indices>
  --up y | -y | z   which input axis points up (rotated so that up = +y, handedness kept)
Usage: python -I lab_confirm.py <data_dir> <out.json> [--layout smpl24] [--up=y]   (write --up=-y with the = sign)"""
import os, sys, csv, json, argparse
import numpy as np

FPS = 30.0
UP = np.array([0.0, 1.0, 0.0])
NEED = ["pelvis", "L_hip", "R_hip", "L_knee", "R_knee", "L_ankle", "R_ankle", "L_foot", "R_foot", "L_shoulder", "R_shoulder"]
LAYOUTS = {
    "smpl24": {"pelvis": 0, "L_hip": 1, "R_hip": 2, "L_knee": 4, "R_knee": 5, "L_ankle": 7, "R_ankle": 8, "L_foot": 10, "R_foot": 11,
               "L_shoulder": 16, "R_shoulder": 17},
    # MediaPipe Pose landmarks (person's own left/right); pelvis = mid-hip; foot = foot_index (toe tip)
    "mediapipe33": {"L_hip": 23, "R_hip": 24, "L_knee": 25, "R_knee": 26, "L_ankle": 27, "R_ankle": 28, "L_foot": 31, "R_foot": 32,
                    "L_shoulder": 11, "R_shoulder": 12},
}
J = {n: i for i, n in enumerate(NEED)}
ANG = ["L_hip", "R_hip", "L_knee", "R_knee", "L_ankle", "R_ankle"]


# ---------------- input ----------------
def to_canonical(X, layout, up):
    X = np.asarray(X, float)
    P = np.zeros((len(X), len(NEED), 3))
    for n in NEED:
        if n in layout: P[:, J[n]] = X[:, layout[n]]
    if "pelvis" not in layout: P[:, J["pelvis"]] = (P[:, J["L_hip"]] + P[:, J["R_hip"]]) / 2
    if up == "-y": P = P * np.array([1.0, -1.0, -1.0])            # 180 deg about x
    elif up == "z": P = P[:, :, [0, 2, 1]] * np.array([1.0, 1.0, -1.0])  # -90 deg about x: z -> y, y -> -z
    elif up != "y": raise ValueError("--up must be y, -y or z")
    return P


# ---------------- frames and filters ----------------
def heading_frame(P):
    hip = P[:, J["L_hip"]] - P[:, J["R_hip"]]; hip = hip.copy(); hip[:, 1] = 0
    face = np.cross(hip, UP); face /= np.linalg.norm(face, axis=1, keepdims=True) + 1e-9
    k = max(3, len(P) // 10); ker = np.ones(k) / k
    f = np.stack([np.convolve(face[:, i], ker, mode="same") for i in range(3)], 1)
    f[:, 1] = 0; f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-9
    return f, np.cross(UP, f)


def _yaw(vec, f, lat): return np.arctan2(-np.einsum("ti,ti->t", vec, f), np.einsum("ti,ti->t", vec, lat))


def _hilbert(x):
    n = x.shape[-1]; X = np.fft.fft(x); h = np.zeros(n); h[0] = 1
    if n % 2 == 0: h[n // 2] = 1; h[1:n // 2] = 2
    else: h[1:(n + 1) // 2] = 2
    return np.fft.ifft(X * h)


def _bandpass(x, fps, lo=0.3, hi=3.0):
    x = x - x.mean(); n = len(x); fr = np.fft.rfftfreq(n, 1 / fps); X = np.fft.rfft(x); X[(fr < lo) | (fr > hi)] = 0
    return np.fft.irfft(X, n)


def hampel(x, k=3, n_sigma=3.0):
    T = len(x); y = x.copy(); pad = np.pad(x, ((k, k), (0, 0)), mode="edge")
    win = np.stack([pad[i:i + T] for i in range(2 * k + 1)], 0); med = np.median(win, 0)
    mad = 1.4826 * np.median(np.abs(win - med), 0); bad = np.abs(x - med) > n_sigma * mad; y[bad] = med[bad]; return y


def savgol(x, w=9, p=2):
    w = min(w, len(x) - (1 - len(x) % 2)); w = max(w, p + 2 + (p % 2 == 0)); w += (w % 2 == 0); h = w // 2
    c = np.linalg.pinv(np.vander(np.arange(-h, h + 1), p + 1, increasing=True))[0]
    pad = np.concatenate([x[h:0:-1], x, x[-2:-h - 2:-1]], 0)
    return np.stack([np.convolve(pad[:, j], c[::-1], mode="valid") for j in range(x.shape[1])], 1)


# ---------------- features ----------------
def sagittal(P):
    f, _ = heading_frame(P)
    def v2(a, b): v = P[:, J[b]] - P[:, J[a]]; return np.stack([np.einsum("ti,ti->t", v, f), v @ UP], 1)
    def ang(a, b): return np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))
    d = {}
    for s in "LR":
        trunk, thigh = v2(f"{s}_shoulder", f"{s}_hip"), v2(f"{s}_hip", f"{s}_knee")
        shank, foot = v2(f"{s}_knee", f"{s}_ankle"), v2(f"{s}_ankle", f"{s}_foot")
        d[f"{s}_hip"], d[f"{s}_knee"], d[f"{s}_ankle"] = ang(trunk, thigh), -ang(thigh, shank), ang(shank, foot)
    return np.stack([np.unwrap(d[n]) for n in ANG], 1)


def norm_pm1(x):
    q1, q3 = np.percentile(x, [25, 75], axis=0); rb = (x - q1) / np.maximum(q3 - q1, 1e-9)
    lo, hi = rb.min(0), rb.max(0); return 2 * (rb - lo) / np.maximum(hi - lo, 1e-9) - 1


def walk_features(P, fps):
    T = max(20, int(round(len(P) / fps * FPS))); t0, t1 = np.linspace(0, 1, len(P)), np.linspace(0, 1, T)
    Q = P.reshape(len(P), -1); Q = np.stack([np.interp(t1, t0, Q[:, i]) for i in range(Q.shape[1])], 1)
    Q = savgol(hampel(Q, 3), 9, 2).reshape(T, len(NEED), 3)
    A = sagittal(Q); V = np.gradient(A, 1.0 / FPS, axis=0); phi = np.arctan2(norm_pm1(A), norm_pm1(V)); i = {n: k for k, n in enumerate(ANG)}
    def pair(a, b):
        d = phi[:, i[a]] - phi[:, i[b]]; return abs(np.exp(1j * d).mean()), np.std(np.angle(np.exp(1j * np.diff(d))))
    out = {}
    for nm, (a, b) in {"ka": ("knee", "ankle"), "hk": ("hip", "knee")}.items():
        L, R = pair(f"L_{a}", f"L_{b}"), pair(f"R_{a}", f"R_{b}")
        out[f"{nm}_plv"], out[f"{nm}_jitter"] = (L[0] + R[0]) / 2, (L[1] + R[1]) / 2
    # axial coordination and speed at native rate
    f, lat = heading_frame(P)
    yp = np.unwrap(_yaw(P[:, J["L_hip"]] - P[:, J["R_hip"]], f, lat)); yt = np.unwrap(_yaw(P[:, J["L_shoulder"]] - P[:, J["R_shoulder"]], f, lat))
    rel = np.angle(np.exp(1j * (np.angle(_hilbert(_bandpass(yt, fps))) - np.angle(_hilbert(_bandpass(yp, fps))))))
    out["trunk_pelvis_relph"] = float(np.degrees(np.mean(np.abs(rel))))
    leg = np.median(np.linalg.norm(P[:, J["L_knee"]] - P[:, J["L_hip"]], axis=1) + np.linalg.norm(P[:, J["L_ankle"]] - P[:, J["L_knee"]], axis=1))
    vel = np.einsum("ti,ti->t", np.gradient(P[:, J["pelvis"]], axis=0) * fps, f)
    out["speed_pelvis"] = float(np.mean(vel) / leg)
    out["walks_forward"] = bool(np.mean(vel) > 0)
    return out


# ---------------- statistics ----------------
def auc(s, y):
    s = np.asarray(s, float); y = np.asarray(y, bool); r = np.argsort(np.argsort(s, kind="mergesort")).astype(float) + 1
    for v in np.unique(s):
        m = s == v
        if m.sum() > 1: r[m] = r[m].mean()
    n1, n0 = y.sum(), (~y).sum(); return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot_idx(y, rng):
    i1, i0 = np.where(y)[0], np.where(~y)[0]; return np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))])


def ci(v): return [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]


def logit_fit(X, y, lam=1.0, it=50):
    mu, sd = X.mean(0), X.std(0) + 1e-9; Z = np.column_stack([np.ones(len(X)), (X - mu) / sd]); b = np.zeros(Z.shape[1])
    Pn = np.eye(Z.shape[1]) * lam; Pn[0, 0] = 0
    for _ in range(it):
        p = 1 / (1 + np.exp(-Z @ b)); W = p * (1 - p) + 1e-9
        bn = np.linalg.solve(Z.T @ (W[:, None] * Z) + Pn, Z.T @ (W * (Z @ b) + (y - p)))
        if np.max(abs(bn - b)) < 1e-8: b = bn; break
        b = bn
    return lambda Xn: 1 / (1 + np.exp(-(np.column_stack([np.ones(len(Xn)), (Xn - mu) / sd]) @ b)))


def loo_prob(X, y):
    p = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.arange(len(y)) != i; p[i] = logit_fit(X[tr], y[tr].astype(float))(X[i:i + 1])[0]
    return p


def signflip(d, rng, n=20000):
    obs = d.mean(); nul = (rng.choice([-1, 1], (n, len(d))) * d).mean(1)
    return float(obs), float((1 + np.sum(np.abs(nul) >= abs(obs))) / (n + 1))


def matched_pairs(sa, sb, caliper=0.10):
    cand = sorted((abs(sa[i] - sb[j]), i, j) for i in range(len(sa)) for j in range(len(sb))); ua, ub, out = set(), set(), []
    for d, i, j in cand:
        if d <= caliper and i not in ua and j not in ub: out.append((i, j)); ua.add(i); ub.add(j)
    return out


# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("data_dir"); ap.add_argument("out")
    ap.add_argument("--layout", default="smpl24"); ap.add_argument("--up", default="y"); a = ap.parse_args()
    layout = LAYOUTS[a.layout] if a.layout in LAYOUTS else {k: int(v) for k, v in json.load(open(a.layout)).items()}
    miss = [n for n in NEED if n not in layout and n != "pelvis"]
    if miss: sys.exit(f"layout is missing joints: {miss}")
    meta = list(csv.DictReader(open(os.path.join(a.data_dir, "meta.csv"), newline="", encoding="utf-8-sig")))
    rows, skipped = [], []
    for m in meta:
        g = m["group"].strip().upper()
        if g not in ("PD", "HC", "OTHER"): skipped.append((m["walk_id"], "group")); continue
        X = np.load(os.path.join(a.data_dir, "walks", m["walk_id"] + ".npy"), allow_pickle=False)
        fps = float(m["fps"])
        if len(X) < 15: skipped.append((m["walk_id"], "fewer than 15 frames")); continue
        f = walk_features(to_canonical(X, layout, a.up), fps)
        f.update(subject=m["subject"].strip(), group=g, speed_meta=(float(m["speed"]) if m.get("speed", "").strip() else None))
        rows.append(f)
    use_meta = all(r["speed_meta"] is not None for r in rows)
    for r in rows: r["speed"] = r["speed_meta"] if use_meta else r["speed_pelvis"]
    res = {"n_walks": len(rows), "skipped": skipped, "speed_source": "meta.csv" if use_meta else "pelvis / leg length (1/s)",
           "walks_with_hip_facing_opposite_to_travel": int(sum(not r["walks_forward"] for r in rows)),
           "layout": a.layout, "up": a.up, "warnings": []}
    if not use_meta and np.median([r["speed"] for r in rows]) < 0.2:
        res["warnings"].append("pelvis speed is near zero (treadmill or wrong axes?): add a speed column to meta.csv")
    if res["walks_with_hip_facing_opposite_to_travel"] > 0.2 * len(rows):
        res["warnings"].append("many walks face opposite to the travel direction: check left/right labels and --up")
    subj = sorted({r["subject"] for r in rows}); F = ["ka_plv", "trunk_pelvis_relph", "speed", "ka_jitter", "hk_jitter", "hk_plv"]
    S = {s: {k: float(np.mean([r[k] for r in rows if r["subject"] == s])) for k in F} for s in subj}
    for s in subj:
        gs = {r["group"] for r in rows if r["subject"] == s}
        if len(gs) > 1: sys.exit(f"subject {s} has more than one group: {gs}")
        S[s]["group"] = gs.pop()
    G = np.array([S[s]["group"] for s in subj]); V = {k: np.array([S[s][k] for s in subj]) for k in F}
    res["n_people"] = {g: int((G == g).sum()) for g in ("PD", "HC", "OTHER")}
    rng = np.random.default_rng(0); NB, NP = 5000, 20000
    # ---- H1 ----
    h = np.isin(G, ["PD", "HC"]); y = G[h] == "PD"; ka, sp = V["ka_plv"][h], V["speed"][h]
    if y.sum() and (~y).sum():
        lo, hi = max(sp[y].min(), sp[~y].min()), min(sp[y].max(), sp[~y].max()); z = (sp >= lo) & (sp <= hi)
        H1 = {"zone": [round(float(lo), 3), round(float(hi), 3)], "n_PD": int(y[z].sum()), "n_HC": int((~y[z]).sum())}
        if y[z].sum() >= 8 and (~y[z]).sum() >= 8:
            yz, kz, sz = y[z], ka[z], sp[z]; B = [boot_idx(yz, rng) for _ in range(NB)]
            H1.update(auc_ka_plv=round(auc(kz, yz), 3), ci=ci([auc(kz[b], yz[b]) for b in B]),
                      auc_speed=round(auc(-sz, yz), 3), speed_ci=ci([auc(-sz[b], yz[b]) for b in B]),
                      diff_ci=ci([auc(kz[b], yz[b]) - auc(-sz[b], yz[b]) for b in B]),
                      speed_mean_PD=round(float(sz[yz].mean()), 3), speed_mean_HC=round(float(sz[~yz].mean()), 3))
            nul = np.array([auc(kz, rng.permutation(yz)) for _ in range(NP)]); H1["perm_p"] = float((1 + np.sum(nul >= auc(kz, yz))) / (NP + 1))
            H1["PASS"] = bool(H1["ci"][0] > 0.5 and H1["perm_p"] < 0.05); H1["STRONG_PASS"] = bool(H1["PASS"] and H1["diff_ci"][0] > 0)
        else:
            H1["verdict"] = "not testable (fewer than 8 per group in the zone)"
    else:
        H1 = {"verdict": "not testable (PD or HC missing)"}
    res["H1"] = H1
    # ---- H2 ----
    o = np.isin(G, ["PD", "OTHER"]); y2 = G[o] == "PD"
    if y2.sum() and (~y2).sum():
        tp, k2, s2 = V["trunk_pelvis_relph"][o], V["ka_plv"][o], V["speed"][o]; ip, io = np.where(y2)[0], np.where(~y2)[0]
        pr = matched_pairs(s2[ip], s2[io]); H2 = {"n_pairs": len(pr), "n_PD": int(y2.sum()), "n_OTHER": int((~y2).sum())}
        if len(pr) >= 10:
            I, Jx = ip[[p[0] for p in pr]], io[[p[1] for p in pr]]
            d, p = signflip(tp[I] - tp[Jx], rng); H2.update(trunk_pelvis_diff_deg=round(d, 3), p=p, pairs_PD_higher=int(np.sum(tp[I] > tp[Jx])),
                                                         speed_gap_mean=round(float(np.mean(s2[I] - s2[Jx])), 4))
            H2["PASS"] = bool(d > 0 and p < 0.05)
            dk, pk = signflip(k2[I] - k2[Jx], rng); H2["secondary_ka_plv_pair_diff"] = [round(dk, 4), pk]
        else:
            H2["verdict"] = "not testable (fewer than 10 speed-matched pairs)"
        H2["secondary_ka_plv_auc"] = round(auc(k2, y2), 3); H2["secondary_speed_auc"] = round(auc(-s2, y2), 3)
    else:
        H2 = {"verdict": "not testable (PD or OTHER missing)"}
    res["H2"] = H2
    # ---- H3 ----
    if y.sum() >= 3 and (~y).sum() >= 3:
        yf = y.astype(float); p1 = loo_prob(sp[:, None], yf); amb = (p1 > 0.2) & (p1 < 0.8)
        def two(kv):
            X = np.column_stack([sp, kv]); p2 = p1.copy()
            for i in np.where(amb)[0]:
                tr = np.arange(len(y)) != i; p2[i] = logit_fit(X[tr], yf[tr])(X[i:i + 1])[0]
            return p2
        H3 = {"n_ambiguous": int(amb.sum()), "ambiguous_PD": int(y[amb].sum())}
        if amb.sum() >= 6:
            pf = two(ka); dobs = auc(pf, y) - auc(p1, y); B = [boot_idx(y, rng) for _ in range(NB)]
            nul = np.array([auc(two(rng.permutation(ka)), y) - auc(p1, y) for _ in range(1000)])
            acc = lambda p, m=slice(None): round(float(np.mean((p[m] > 0.5) == y[m])), 3)
            H3.update(auc_speed=round(auc(p1, y), 3), auc_two_stage=round(auc(pf, y), 3), auc_diff=round(dobs, 3),
                      auc_diff_ci=ci([auc(pf[b], y[b]) - auc(p1[b], y[b]) for b in B]), shuffled_p=float((1 + np.sum(nul >= dobs)) / 1001),
                      acc_speed=acc(p1), acc_two_stage=acc(pf), acc_ambiguous_speed=acc(p1, amb), acc_ambiguous_two_stage=acc(pf, amb))
            H3["PASS"] = bool(H3["auc_diff_ci"][0] > 0 and H3["shuffled_p"] < 0.05)
        else:
            H3["verdict"] = "not testable (fewer than 6 ambiguous people)"
    else:
        H3 = {"verdict": "not testable (too few PD or HC)"}
    res["H3"] = H3
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    with open(os.path.splitext(a.out)[0] + "_people.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["subject", "group"] + F)
        for s in subj: w.writerow([s, S[s]["group"]] + [round(S[s][k], 5) for k in F])
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
