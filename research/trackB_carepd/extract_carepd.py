"""CARE-PD canonical pickles -> joints (FK) -> PD concepts per walk.
Reads only the four cohorts with UPDRS 3.10 labels unless told otherwise.
Usage: python -I extract_carepd.py <dir with *_canonical.pkl> <out_dir> [cohort ...]
Writes out_dir/records.json (one row per walk) and out_dir/joints_<cohort>.npz
(object arrays of (T,24,3) float32 joints + ids, for the ERP step)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from safe_pickle import safe_load
from smpl_fk import fk
from pd_concepts import concepts

COHORTS = ["3DGait", "BMCLab", "PD-GaM", "T-SDU-PD"]


def walks(data):
    for sid, ws in data.items():
        for wid, w in ws.items():
            yield str(sid), str(wid), w


def main(src, out, cohorts):
    os.makedirs(out, exist_ok=True); recs = []; shapes = {}
    for c in cohorts:
        path = os.path.join(src, f"{c}_canonical.pkl")
        if not os.path.exists(path):
            print("missing", path); continue
        data = safe_load(path); J, ids = [], []
        for sid, wid, w in walks(data):
            pose, trans, fps = np.asarray(w["pose"]), w.get("trans"), float(w.get("fps") or 30)
            shapes.setdefault(c, set()).add(tuple(pose.shape[1:]))
            P = fk(pose, None if trans is None else np.asarray(trans))
            row = dict(cohort=c, subject=sid, walk=wid, updrs=w.get("UPDRS_GAIT"),
                       medication=w.get("medication"), other=w.get("other"), fps=fps)
            try:
                row.update(concepts(P, fps))
            except Exception as e:                 # keep the walk, flag it
                row["error"] = repr(e)
            recs.append(row); J.append(P.astype(np.float32)); ids.append(f"{sid}/{wid}")
        arr = np.empty(len(J), dtype=object); arr[:] = J
        np.savez_compressed(os.path.join(out, f"joints_{c}.npz"), joints=arr, ids=np.array(ids))
        print(c, "walks", len(J), "pose shapes", shapes[c], flush=True)
    json.dump(recs, open(os.path.join(out, "records.json"), "w"), default=lambda o: o.item() if hasattr(o, "item") else str(o))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:] or COHORTS)
