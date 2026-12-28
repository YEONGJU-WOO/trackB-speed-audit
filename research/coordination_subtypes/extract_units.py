"""Compute per-walk ERP coordination statistics for CARE-PD (5 cohorts) and aggregate them per unit
(person x medication state). Usage: python3 -I extract_units.py <trackB_out> <trackB_out_dne> <out.npz>"""
import os, sys, json, time
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import coord_features as cf

LAY = cf.LAYOUTS["smpl24"]


def one(args):
    P, fps = args
    return cf.walk(cf.to_canonical(P, LAY, "y"), fps)


def items(src):
    recs = json.load(open(os.path.join(src, "records.json"))); key = {(r["cohort"], f'{r["subject"]}/{r["walk"]}'): r for r in recs}
    for f in sorted(os.listdir(src)):
        if not f.startswith("joints_"): continue
        c = f[len("joints_"):-4]; d = np.load(os.path.join(src, f), allow_pickle=True)   # project's own file
        for P, i in zip(d["joints"], d["ids"]):
            r = key[(c, str(i))]
            if "error" not in r: yield np.asarray(P, float), r


def main(a, b, out):
    t0 = time.time(); its = list(items(a)) + list(items(b)); print(len(its), "walks", flush=True)
    with Pool(4) as pool: W = pool.map(one, [(P, r["fps"]) for P, r in its], chunksize=8)
    print("features", round(time.time() - t0), "s", flush=True)
    units = {}
    for (P, r), w in zip(its, W):
        u = (r["cohort"], str(r["subject"]), str(r.get("medication")))
        units.setdefault(u, []).append((r, w))
    rows = []; n = len(cf.SIG)
    for u, L in units.items():
        nw = sum(w["n_win"] for _, w in L)
        rec = {"cohort": u[0], "subject": u[1], "med": u[2], "group": str(L[0][0].get("other")), "n_walks": len(L), "n_win": nw,
               "updrs": (float(np.mean([r["updrs"] for r, _ in L])) if L[0][0].get("updrs") is not None else np.nan),
               "speed_rec": float(np.mean([r["speed"] for r, _ in L])), "cadence_rec": float(np.mean([r["cadence"] for r, _ in L])),
               "speed": float(np.mean([w["speed"] for _, w in L])), "cadence": float(np.mean([w["cadence"] for _, w in L])),
               "arm_swing": float(np.mean([r["arm_swing_mean"] for r, _ in L])), "axial_rot_range": float(np.mean([r["axial_rot_range"] for r, _ in L]))}
        if nw:
            rec["plv"] = sum(w["plv"] for _, w in L) / nw; rec["cm"] = sum(w["cm"] for _, w in L) / nw; rec["jit"] = sum(w["jit"] for _, w in L) / nw
            pw = np.concatenate([w["plv_w"] for _, w in L], 0); rec["plv_half"] = np.stack([pw[0::2].mean(0), pw[1::2].mean(0) if len(pw) > 1 else pw[0]])
            rec["rom"] = np.mean([w["rom"] for _, w in L if w["n_win"]], 0)
        rows.append(rec)
    keep = [r for r in rows if r["n_win"] > 0]
    print("units", len(rows), "with windows", len(keep), {c: sum(r["cohort"] == c for r in keep) for c in sorted({r["cohort"] for r in keep})})
    meta = [{k: v for k, v in r.items() if not isinstance(v, np.ndarray)} for r in keep]
    np.savez(out, plv=np.stack([r["plv"] for r in keep]), cm=np.stack([r["cm"] for r in keep]), jit=np.stack([r["jit"] for r in keep]),
             plv_half=np.stack([r["plv_half"] for r in keep]), rom=np.stack([r["rom"] for r in keep]), meta=json.dumps(meta))
    sp = np.array([[m["speed"], m["speed_rec"], m["cadence"], m["cadence_rec"]] for m in meta])
    print("speed own vs records r", np.corrcoef(sp[:, 0], sp[:, 1])[0, 1].round(4), "cadence r", np.corrcoef(sp[:, 2], sp[:, 3])[0, 1].round(4), round(time.time() - t0), "s")


if __name__ == "__main__":
    main(*sys.argv[1:4])
