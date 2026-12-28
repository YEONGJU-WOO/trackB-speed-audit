"""Stride-normalised ERP curves (PLAN_timeseries.md 1-2). For each walk: 30 fps signals as coord_features,
heel strikes by the Zeni rule (ankle forward position relative to pelvis peaks), strides 0.6-2.0 s, first and
last stride dropped when a walk has >= 4 strides of that foot; each stride resampled to 51 points.
Per stride and pair: cos dphi, sin dphi, dPD. Usage: python3 -I ts_extract.py <trackB_out> <trackB_out_dne> <out.npz>"""
import os, sys, json, time
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import coord_features as cf
from extract_units import items

NPT = 51
# pairs stored on LEFT strides (all) and on RIGHT strides (right-side ones)
PAIRS_L = [("L_hip", "L_knee"), ("L_knee", "L_ankle"), ("L_hip", "R_hip"), ("L_arm", "R_arm"), ("R_arm", "L_hip"), ("thorax_yaw", "pelvis_yaw"),
           ("pelvis_yaw", "L_hip"), ("R_hip", "R_knee"), ("R_knee", "R_ankle"), ("L_arm", "R_hip"), ("pelvis_yaw", "R_hip")]
PAIRS_R = [("R_hip", "R_knee"), ("R_knee", "R_ankle"), ("L_arm", "R_hip"), ("pelvis_yaw", "R_hip")]
LAY = cf.LAYOUTS["smpl24"]


def strikes(x):
    rng = x.max() - x.min(); xm = x - x.mean()
    if rng < 1e-6: return []
    pk = [i for i in range(1, len(x) - 1) if xm[i] >= xm[i - 1] and xm[i] > xm[i + 1] and xm[i] > 0.1 * rng]
    keep = []
    for i in pk:
        if keep and i - keep[-1] < 0.5 * cf.FPS:
            if x[i] > x[keep[-1]]: keep[-1] = i
        else: keep.append(i)
    return keep


def one(args):
    P, fps = args; P = cf.to_canonical(P, LAY, "y")
    T = max(20, int(round(len(P) / fps * cf.FPS))); t0, t1 = np.linspace(0, 1, len(P)), np.linspace(0, 1, T)
    Q = P.reshape(len(P), -1); Q = np.stack([np.interp(t1, t0, Q[:, i]) for i in range(Q.shape[1])], 1)
    Q = cf.savgol(cf.hampel(Q, 3), 9, 2).reshape(T, len(cf.NEED), 3)
    A = cf.signals(Q); V = np.gradient(A, 1.0 / cf.FPS, axis=0); xn, wn = cf.norm_pm1(A), cf.norm_pm1(V)
    phi = np.arctan2(xn, wn); PD = np.sqrt(xn ** 2 + wn ** 2); f, _ = cf.heading_frame(Q)
    out = {}
    for side, prs in (("L", PAIRS_L), ("R", PAIRS_R)):
        x = np.einsum("ti,ti->t", Q[:, cf.J[f"{side}_ankle"]] - Q[:, cf.J["pelvis"]], f); hs = strikes(x)
        st = [(a, b) for a, b in zip(hs[:-1], hs[1:]) if 0.6 * cf.FPS <= b - a <= 2.0 * cf.FPS]
        if len(st) >= 4: st = st[1:-1]
        C = np.zeros((len(st), len(prs), 3, NPT), np.float32); dur = []
        for k, (a, b) in enumerate(st):
            tt = np.linspace(a, b, NPT); dur.append((b - a) / cf.FPS)
            for j, (p, q) in enumerate(prs):
                d = phi[a:b + 1, cf.S[p]] - phi[a:b + 1, cf.S[q]]; dp = PD[a:b + 1, cf.S[p]] - PD[a:b + 1, cf.S[q]]; ti = np.arange(a, b + 1)
                C[k, j] = [np.interp(tt, ti, np.cos(d)), np.interp(tt, ti, np.sin(d)), np.interp(tt, ti, dp)]
        out[side] = (C, np.array(dur))
    return out


def main(a, b, outp):
    t0 = time.time(); its = list(items(a)) + list(items(b))
    with Pool(4) as pool: W = pool.map(one, [(P, r["fps"]) for P, r in its], chunksize=8)
    U = json.loads(str(np.load(os.path.join(HERE, "out/units.npz"))["meta"])); ukey = {(u["cohort"], u["subject"], u["med"]): i for i, u in enumerate(U)}
    res = {}
    for side in ("L", "R"):
        Cs, uid, wid, dur = [], [], [], []
        for w_i, ((P, r), w) in enumerate(zip(its, W)):
            C, d = w[side]; key = (r["cohort"], str(r["subject"]), str(r.get("medication")))
            if not len(C) or key not in ukey: continue
            Cs.append(C); uid += [ukey[key]] * len(C); wid += [w_i] * len(C); dur += d.tolist()
        res[f"C{side}"] = np.concatenate(Cs); res[f"u{side}"] = np.array(uid); res[f"w{side}"] = np.array(wid); res[f"d{side}"] = np.array(dur)
        print(side, "strides", len(uid), "duration median", round(float(np.median(dur)), 3), "IQR", np.percentile(dur, [25, 75]).round(3), flush=True)
    nL = np.bincount(res["uL"], minlength=len(U)); coh = np.array([u["cohort"] for u in U])
    print("units with >=3 left strides", {c: f"{int(np.sum((nL >= 3) & (coh == c)))}/{int(np.sum(coh == c))}" for c in np.unique(coh)})
    print("units with >=10 left strides", {c: int(np.sum((nL >= 10) & (coh == c))) for c in np.unique(coh)}, round(time.time() - t0), "s")
    np.savez_compressed(outp, **res)


if __name__ == "__main__":
    main(*sys.argv[1:4])
