"""How well do video-only speed proxies track true walking speed? CARE-PD walks seen by a simulated frontal phone camera.
Criteria written before running (2026-12-21): a proxy is "usable for the speed audit" if its within-cohort Spearman rho
with true speed is >= 0.7 in at least 3 of 4 cohorts; "rank-only" if 0.4-0.7; otherwise "not usable".
Simulation: pinhole camera (f = 1400 px, 1080 x 1920 portrait) placed 1.5 m beyond the end of the walk on its
straight-line heading, at pelvis height, the person walking toward it; Gaussian pixel noise (sd 3 px) on every joint.
This is idealised (straight approach, known geometry, no detector errors) and gives an upper bound on proxy quality.
Usage: python -I proxy_check.py <trackB_carepd/out dir> <out.json>"""
import os, sys, json
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "lab"))
from speed_proxies import cadence_2d, approach_speed_bh, body_height_px

COH = ["BMCLab", "PD-GaM", "T-SDU-PD", "3DGait"]; F, W, H = 1400.0, 1080, 1920
rng = np.random.default_rng(0)
STRESS = os.environ.get("STRESS") == "1"   # sd 8 px noise, camera off the walking line by up to 0.8 m, height +-0.3 m


def simulate(P, fps):
    if fps > 100:
        k = int(round(fps / 30)); P = P[::k]; fps = fps / k
    pel = P[:, 0]; d = pel[-1] - pel[0]; d[1] = 0; dist = np.linalg.norm(d)
    if dist < 0.8 or len(P) < 45:
        return None
    hd = d / dist; up = np.array([0, 1.0, 0]); lat = np.cross(up, hd)
    cam = pel[-1] + 1.5 * hd; cam[1] = np.median(pel[:, 1])
    if STRESS:
        cam = cam + rng.uniform(-0.8, 0.8) * lat; cam[1] += rng.uniform(-0.3, 0.3)
    rel = P - cam; Z = -(rel @ hd); X = rel @ lat; Y = rel @ up
    if np.min(Z) < 0.5:
        return None
    uv = np.stack([F * X / Z + W / 2, -F * Y / Z + H / 2], -1) + rng.normal(0, 8 if STRESS else 3, P.shape[:2] + (2,))
    h = body_height_px(uv[:, 16], uv[:, 17], uv[:, 7], uv[:, 8])
    cad, _ = cadence_2d(uv[:, 7], uv[:, 8], h, fps)
    return dict(cadence_2d=cad, speed_bh=approach_speed_bh(h, fps, F), dist=float(dist),
                sh_ank_m=float(np.median(np.abs(((P[:, 16] + P[:, 17]) / 2 - (P[:, 7] + P[:, 8]) / 2) @ up))))


def main(src, out):
    recs = {(r["cohort"], str(r["subject"]), str(r["walk"])): r for r in json.load(open(os.path.join(src, "records.json")))
            if r.get("updrs") is not None and "error" not in r}
    rows = []
    for c in COH:
        z = np.load(os.path.join(src, f"joints_{c}.npz"), allow_pickle=True)    # project's own extraction output
        for P, i in zip(z["joints"], z["ids"]):
            sid, wid = str(i).split("/", 1); r = recs.get((c, sid, wid))
            if r is None:
                continue
            s = simulate(np.asarray(P, float), float(r["fps"]))
            if s:
                rows.append(dict(cohort=c, subject=sid, updrs=int(r["updrs"]), speed=r["speed"], cadence=r["cadence"], **s))
    res = {"n_walks": {c: sum(r["cohort"] == c for r in rows) for c in COH}, "within_cohort": {}}
    for c in COH:
        R = [r for r in rows if r["cohort"] == c and np.isfinite(r["cadence_2d"]) and np.isfinite(r["speed_bh"])]
        g = lambda k: np.array([r[k] for r in R], float)
        res["within_cohort"][c] = dict(
            n=len(R),
            rho_speedproxy_truespeed=spearmanr(g("speed_bh"), g("speed"))[0],
            rho_cadence2d_truecadence=spearmanr(g("cadence_2d"), g("cadence"))[0],
            rho_cadence2d_truespeed=spearmanr(g("cadence_2d"), g("speed"))[0],
            rho_updrs_truespeed=spearmanr(g("updrs"), g("speed"))[0],
            rho_updrs_speedproxy=spearmanr(g("updrs"), g("speed_bh"))[0],
            rho_updrs_cadence2d=spearmanr(g("updrs"), g("cadence_2d"))[0],
            cadence_abs_err_median=float(np.median(np.abs(g("cadence_2d") - g("cadence")))))
    for k in ("rho_speedproxy_truespeed", "rho_cadence2d_truespeed"):
        n = sum(res["within_cohort"][c][k] >= 0.7 for c in COH); m = sum(res["within_cohort"][c][k] >= 0.4 for c in COH)
        res[f"verdict_{k}"] = "usable" if n >= 3 else ("rank-only" if m >= 3 else "not usable")
    json.dump(res, open(out, "w"), indent=1, default=float); print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
