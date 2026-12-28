"""PD-only confirmation in a held-out clinical cohort (standalone, numpy only). For the Track B paper's
replication section. Built for the worst case: ~21 PD patients, one frontal phone video each, no controls,
no measured walking distance.

PRE-REGISTRATION (fixed 2026-12-21, before any CNUH data was seen; do not edit after looking at results)
With n ~ 21 these are confirmations of DIRECTION only: a pass means "the public-data finding is seen again",
never an effect-size estimate, and a non-pass is reported as "not shown", not as evidence of absence.
Unit = person (mean over that person's walks). Only people with a UPDRS 3.10 score are used.
R1-R3 need >= 8 people with a score, a speed and the prediction, else NOT TESTABLE.

Inputs: <data_dir>/meta.csv with columns
  walk_id, subject, fps, updrs (MDS-UPDRS 3.10, 0-4), speed  (approach_speed_bh from video_to_walks.py when no
  distance was measured; any speed unit works, all rows must use the same one)
  optional pred_<name>   per-walk predicted 3.10 score of any model (e.g. pred_motionbert, pred_potr, or the lab's
                          own model); each pred_ column is one predictor
  optional part3_L, part3_R  sums of the lateralised Part III items per side (rigidity 3.3, finger tapping 3.4,
                          hand movements 3.5, pronation-supination 3.6, toe tapping 3.7, leg agility 3.8, postural
                          and kinetic tremor 3.15-3.16, rest tremor amplitude 3.17), or
  optional worse_side    L or R (clinician's judgement), used only if part3_L/part3_R are absent
  optional med           ON / OFF (reported, not used to select; select walks before running if needed)
<data_dir>/walks/<walk_id>.npy  (T, K, 3) 3D joints (lab_confirm layouts; MediaPipe world coordinates are fine).

R1 speed shortcut, per predictor: rho_s = Spearman(pred, speed) across people. Expected negative (slower -> higher).
   REPLICATED     rho_s <= -0.5 and one-sided permutation p < 0.05 (10,000 permutations)
   PARTIAL        rho_s < 0 and p < 0.05 but rho_s > -0.5
   NOT SHOWN      otherwise
   Descriptive: R2 of a straight-line fit of pred on speed (comparable to the public audit's speed share).
R2 speed-only baseline vs model, against true 3.10: d = Spearman(updrs, pred) - Spearman(updrs, -speed),
   person bootstrap 95% CI (5,000). MODEL BETTER if CI lower bound > 0; SPEED AT LEAST AS GOOD if d <= 0;
   otherwise NO DIFFERENCE SHOWN.
R3 beyond speed, per predictor: partial Spearman of pred and updrs given speed (ranks, linear residuals),
   two-sided permutation p (10,000) of the pred residuals, Holm across predictors.
   BEYOND-SPEED SIGNAL if Holm p < 0.05 and rho > 0; otherwise NOT SHOWN (consistent with the public audit).
R4 lateral check, only if part3_L/part3_R or worse_side exist:
   ERP side score S = mean over hip-knee and knee-ankle of (PLV right - PLV left) of sagittal phase (lab_confirm
   definition, per side), averaged over the person's walks; S > 0 flags the LEFT side as less coordinated.
   Clinical side D = part3_L - part3_R (clear if |D| >= 2), or worse_side.
   Needs >= 8 people with a clear side, else NOT TESTABLE.
   MATCHES if the share with sign(S) = clinical worse side is >= 0.70 and one-sided binomial p < 0.05;
   otherwise NOT SHOWN. Secondary: Spearman(D, S); toward-only and away-only agreement (MediaPipe may swap
   left and right when the person faces away).
Abstract / paper sentences for each outcome are fixed in OUTCOME_TEXT below.
Usage: python -I pd_only_check.py <data_dir> <out.json> [--layout mediapipe33] [--up=-y]"""
import os, sys, csv, json, argparse, math
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lab_confirm as LC  # noqa: E402

OUTCOME_TEXT = {
    "R1": {"REPLICATED": "In a held-out clinical cohort (n = {n}), {model}'s predicted gait score again tracked the video-derived walking speed (Spearman {rho:.2f}), as on public data.",
           "PARTIAL": "In a held-out clinical cohort (n = {n}), {model}'s predicted gait score was associated with walking speed in the same direction, but less strongly (Spearman {rho:.2f}).",
           "NOT SHOWN": "In a held-out clinical cohort (n = {n}), {model}'s predictions were not clearly tied to walking speed (Spearman {rho:.2f}); the speed shortcut was not shown there."},
    "R2": {"MODEL BETTER": "There, {model} ranked patients' gait scores better than speed alone (difference in Spearman {d:+.2f}, 95% CI {lo:+.2f} to {hi:+.2f}).",
           "SPEED AT LEAST AS GOOD": "There, speed alone ranked patients' gait scores at least as well as {model} (difference {d:+.2f}).",
           "NO DIFFERENCE SHOWN": "There, {model} and speed alone did not differ clearly in ranking gait scores (difference {d:+.2f}, 95% CI {lo:+.2f} to {hi:+.2f})."},
    "R3": {"BEYOND-SPEED SIGNAL": "Unlike on public data, {model} carried information about the gait score beyond speed (partial Spearman {rho:.2f}, Holm p = {p:.3f}).",
           "NOT SHOWN": "As on public data, no information beyond speed was shown for {model} (partial Spearman {rho:.2f}, Holm p = {p:.2f}; n = {n}, so this is not evidence of absence)."},
    "R4": {"MATCHES": "The side flagged by the coordination explanation matched the clinically worse side in {k} of {m} patients.",
           "NOT SHOWN": "The side flagged by the coordination explanation matched the clinically worse side in {k} of {m} patients, not more than chance.",
           "NOT TESTABLE": "Side-specific clinical scores were not available for enough patients to check the per-patient explanations."},
}
RNG = np.random.default_rng(0)


def rank(x):
    o = np.argsort(x, kind="stable"); r = np.empty(len(x)); r[o] = np.arange(len(x))
    for v in np.unique(x):                      # average ties
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def spear(a, b):
    ra, rb = rank(a), rank(b); ra -= ra.mean(); rb -= rb.mean()
    return float(ra @ rb / (np.sqrt((ra @ ra) * (rb @ rb)) + 1e-12))


def resid(y, x):
    X = np.column_stack([np.ones(len(x)), x]); return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.zeros(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def side_features(P, fps):
    """per-side PLV of hip-knee and knee-ankle sagittal phase (lab_confirm definition)."""
    T = max(20, int(round(len(P) / fps * LC.FPS))); t0, t1 = np.linspace(0, 1, len(P)), np.linspace(0, 1, T)
    Q = P.reshape(len(P), -1); Q = np.stack([np.interp(t1, t0, Q[:, i]) for i in range(Q.shape[1])], 1)
    Q = LC.savgol(LC.hampel(Q, 3), 9, 2).reshape(T, len(LC.NEED), 3)
    A = LC.sagittal(Q); V = np.gradient(A, 1.0 / LC.FPS, axis=0)
    phi = np.arctan2(LC.norm_pm1(A), LC.norm_pm1(V)); i = {n: k for k, n in enumerate(LC.ANG)}
    plv = lambda a, b: float(abs(np.exp(1j * (phi[:, i[a]] - phi[:, i[b]])).mean()))
    out = {}
    for s in "LR":
        out[f"hk_{s}"] = plv(f"{s}_hip", f"{s}_knee"); out[f"ka_{s}"] = plv(f"{s}_knee", f"{s}_ankle")
    out["side_score"] = ((out["hk_R"] - out["hk_L"]) + (out["ka_R"] - out["ka_L"])) / 2
    return out


def perm_p_one_sided_neg(a, b, n=10000):
    obs = spear(a, b); null = np.array([spear(a, RNG.permutation(b)) for _ in range(n)])
    return obs, float((1 + np.sum(null <= obs)) / (n + 1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("data_dir"); ap.add_argument("out")
    ap.add_argument("--layout", default="mediapipe33"); ap.add_argument("--up", default="-y"); a = ap.parse_args()
    layout = LC.LAYOUTS[a.layout] if a.layout in LC.LAYOUTS else {k: int(v) for k, v in json.load(open(a.layout)).items()}
    meta = list(csv.DictReader(open(os.path.join(a.data_dir, "meta.csv"), newline="", encoding="utf-8-sig")))
    preds = [c for c in meta[0].keys() if c.startswith("pred_")]
    lateral = "part3_L" in meta[0] and "part3_R" in meta[0]; worse = "worse_side" in meta[0]
    rows, skipped = [], []
    for m in meta:
        if not m.get("updrs", "").strip() or not m.get("speed", "").strip():
            skipped.append((m["walk_id"], "no updrs or speed")); continue
        X = np.load(os.path.join(a.data_dir, "walks", m["walk_id"] + ".npy"), allow_pickle=False)
        if len(X) < 15:
            skipped.append((m["walk_id"], "fewer than 15 frames")); continue
        f = side_features(LC.to_canonical(X, layout, a.up), float(m["fps"]))
        f.update(subject=m["subject"].strip(), walk=m["walk_id"], updrs=float(m["updrs"]), speed=float(m["speed"]),
                 **{p: (float(m[p]) if m[p].strip() else np.nan) for p in preds})
        if lateral and m["part3_L"].strip() and m["part3_R"].strip():
            f["D"] = float(m["part3_L"]) - float(m["part3_R"])
        elif worse and m["worse_side"].strip().upper() in ("L", "R"):
            f["D"] = 2.0 if m["worse_side"].strip().upper() == "L" else -2.0
        rows.append(f)
    subj = sorted({r["subject"] for r in rows})
    def pm(s, k, sel=lambda r: True):
        v = [r[k] for r in rows if r["subject"] == s and sel(r) and k in r and np.isfinite(r[k])]; return float(np.mean(v)) if v else np.nan
    y = np.array([pm(s, "updrs") for s in subj]); sp = np.array([pm(s, "speed") for s in subj]); n = len(subj)
    res = {"n_people": n, "n_walks": len(rows), "skipped": skipped, "predictors": preds, "speed_only": {}, "R1": {}, "R2": {}, "R3": {},
           "sentences": [], "note": "direction-only confirmation (n ~ 21); see header"}
    res["speed_only"] = {"spearman_updrs_minus_speed": spear(y, -sp)}
    p3 = []
    for p in preds:
        f = np.array([pm(s, p) for s in subj]); ok = np.isfinite(f); fo, yo, so = f[ok], y[ok], sp[ok]; m_ = int(ok.sum())
        if m_ < 8:
            res["R1"][p] = res["R2"][p] = {"n": m_, "verdict": "NOT TESTABLE"}; res["R3"][p] = {"partial_rho": np.nan, "p": 1.0}; p3.append(1.0)
            continue
        rho, pv = perm_p_one_sided_neg(so, fo)
        b = np.polyfit(so, fo, 1); r2 = float(1 - np.sum((fo - np.polyval(b, so)) ** 2) / max(np.sum((fo - fo.mean()) ** 2), 1e-12))
        v1 = "REPLICATED" if (rho <= -0.5 and pv < 0.05) else ("PARTIAL" if (rho < 0 and pv < 0.05) else "NOT SHOWN")
        res["R1"][p] = dict(n=m_, rho_pred_speed=rho, p_one_sided=pv, R2_line=r2, verdict=v1)
        d_obs = spear(yo, fo) - spear(yo, -so); bs = []
        for _ in range(5000):
            j = RNG.integers(0, m_, m_); bs.append(spear(yo[j], fo[j]) - spear(yo[j], -so[j]))
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        v2 = "MODEL BETTER" if lo > 0 else ("SPEED AT LEAST AS GOOD" if d_obs <= 0 else "NO DIFFERENCE SHOWN")
        res["R2"][p] = dict(spearman_updrs_pred=spear(yo, fo), spearman_updrs_minus_speed=spear(yo, -so), diff=d_obs,
                            ci=[float(lo), float(hi)], verdict=v2)
        rf, ry = resid(rank(fo), rank(so)), resid(rank(yo), rank(so))
        prho = float(rf @ ry / (np.linalg.norm(rf) * np.linalg.norm(ry) + 1e-12))
        null = []
        for _ in range(10000):
            q = RNG.permutation(rf); null.append(q @ ry / (np.linalg.norm(q) * np.linalg.norm(ry) + 1e-12))
        pp = float((1 + np.sum(np.abs(null) >= abs(prho))) / 10001); p3.append(pp)
        res["R3"][p] = dict(partial_rho=prho, p=pp)
    if preds:
        for p, h in zip(preds, holm(np.array(p3))):
            r3 = res["R3"][p]; r3["holm_p"] = float(h)
            if res["R1"][p]["verdict"] == "NOT TESTABLE":
                r3["verdict"] = "NOT TESTABLE"; continue
            r3["verdict"] = "BEYOND-SPEED SIGNAL" if (h < 0.05 and r3["partial_rho"] > 0) else "NOT SHOWN"
            name = p[5:]
            res["sentences"] += [OUTCOME_TEXT["R1"][res["R1"][p]["verdict"]].format(n=res["R1"][p]["n"], model=name, rho=res["R1"][p]["rho_pred_speed"]),
                                 OUTCOME_TEXT["R2"][res["R2"][p]["verdict"]].format(model=name, d=res["R2"][p]["diff"], lo=res["R2"][p]["ci"][0], hi=res["R2"][p]["ci"][1]),
                                 OUTCOME_TEXT["R3"][r3["verdict"]].format(model=name, rho=r3["partial_rho"], p=h, n=res["R1"][p]["n"])]
    # ---- R4 ----
    S = np.array([pm(s, "side_score") for s in subj]); D = np.array([pm(s, "D") for s in subj])
    if not np.isfinite(D).any():
        res["R4"] = {"verdict": "NOT TESTABLE", "reason": "no part3_L/part3_R or worse_side columns"}
    else:
        clear = np.isfinite(D) & (np.abs(D) >= 2) & np.isfinite(S); m_ = int(clear.sum())
        R4 = {"n_clear_side": m_, "n_with_lateral": int(np.isfinite(D).sum())}
        if m_ >= 8:
            k = int(np.sum(np.sign(S[clear]) == np.sign(D[clear])))
            pb = float(sum(math.comb(m_, j) for j in range(k, m_ + 1)) / 2 ** m_)
            R4.update(matches=k, share=k / m_, binom_p=pb, verdict="MATCHES" if (k / m_ >= 0.7 and pb < 0.05) else "NOT SHOWN")
            both = np.isfinite(D) & np.isfinite(S); R4["spearman_D_S"] = spear(D[both], S[both])
            for tag in ("toward", "away"):
                St = np.array([pm(s, "side_score", lambda r: tag in r["walk"]) for s in subj]); c2 = clear & np.isfinite(St)
                R4[f"{tag}_only"] = {"n": int(c2.sum()), "matches": int(np.sum(np.sign(St[c2]) == np.sign(D[c2])))}
            res["sentences"].append(OUTCOME_TEXT["R4"][R4["verdict"]].format(k=k, m=m_))
        else:
            R4["verdict"] = "NOT TESTABLE"; res["sentences"].append(OUTCOME_TEXT["R4"]["NOT TESTABLE"])
        res["R4"] = R4
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False, default=float)
    with open(os.path.splitext(a.out)[0] + "_people.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["subject", "updrs", "speed", "side_score", "D"] + preds)
        for i, s in enumerate(subj):
            w.writerow([s, y[i], round(sp[i], 4), round(S[i], 4), D[i]] + [round(pm(s, p), 4) for p in preds])
    print(json.dumps(res, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
