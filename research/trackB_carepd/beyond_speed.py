"""ERP-Concept: does anything survive beyond walking speed? (numpy only, CPU)

Four checks, same protocol as the two-branch run (subject GroupKFold-5, BMCLab weight 5):
 1. residual after speed: held-out median regression, speed spline vs speed spline + concepts;
    subject-bootstrap CI on the MAE change; partial Spearman of each concept with the
    out-of-fold speed residual (concept residualised on speed within cohort), subject level,
    within-cohort permutation, Holm across concepts.
 2. BMCLab on/off within person: concept ~ subject + speed + off, walk level; p by flipping
    on/off per subject (sign-flip), CI by subject bootstrap.
 3. leave-one-cohort-out: speed-only vs constant vs speed+concepts on each held-out cohort.
 4. deferral: on cases the speed model finds ambiguous, do concepts move the prediction
    toward the truth?
Concept features are z-scored within cohort (unsupervised). ERP static features are built
once on all walks (bone directions are fitted without labels).
Usage: python -I beyond_speed.py <extract_out_dir> <out.json>"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from carepd_additive import CFG, CONCEPTS, resample_seq, build_phase_graph, KINEMATIC_TREE
from carepd_gam import group_kfold, metrics, hinge_basis
from twobranch_cpu import PAIRS

CLIN = ["arm_swing_min", "arm_swing_asym", "axial_rot_range", "trunk_pelvis_relph", "pci", "cadence"]


def median_reg(X, y, w, lam=1e-2, iters=60):
    """weighted L1 regression by IRLS (intercept = column 0, unpenalised)."""
    b = np.zeros(X.shape[1]); R = lam * np.eye(X.shape[1]); R[0, 0] = 0
    for _ in range(iters):
        r = np.abs(y - X @ b); a = w / np.maximum(r, 1e-3)
        b = np.linalg.solve(X.T @ (a[:, None] * X) + R, X.T @ (a * y))
    return b


def design(speed, C, knots):
    H, _ = hinge_basis(speed[:, None], knots)
    return np.column_stack([np.ones(len(speed)), H] + ([C] if C is not None else []))


def wmae(y, p, w): return float((w * np.abs(y - p)).sum() / w.sum())


def subj_boot(subj, f, B=1000, seed=0):
    rng = np.random.default_rng(seed); us = np.unique(subj); idx = {u: np.where(subj == u)[0] for u in us}
    out = []
    for _ in range(B):
        s = rng.choice(us, len(us)); out.append(f(np.concatenate([idx[u] for u in s])))
    return np.percentile(out, [2.5, 97.5]).tolist()


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def resid_on_speed(v, speed, coh):
    """residualise v on a cubic in speed, within cohort."""
    out = np.zeros_like(v)
    for c in np.unique(coh):
        m = coh == c; s = (speed[m] - speed[m].mean()) / (speed[m].std() + 1e-9)
        A = np.column_stack([np.ones(m.sum()), s, s ** 2, s ** 3]); out[m] = v[m] - A @ np.linalg.lstsq(A, v[m], rcond=None)[0]
    return out


def holm(ps):
    o = np.argsort(ps); adj = np.zeros(len(ps)); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (len(ps) - i) * ps[j])); adj[j] = run
    return adj.tolist()


def main(src, out):
    t0 = time.time()
    recs = json.load(open(os.path.join(src, "records.json")))
    key = {(r["cohort"], f'{r["subject"]}/{r["walk"]}'): r for r in recs}
    X, R = [], []
    for f in sorted(os.listdir(src)):
        if not f.startswith("joints_"): continue
        c = f[len("joints_"):-4]; d = np.load(os.path.join(src, f), allow_pickle=True)   # our own file
        for P, i in zip(d["joints"], d["ids"]):
            r = key[(c, str(i))]
            if r.get("updrs") is None or "error" in r: continue
            X.append(resample_seq(P, CFG.resample_T)); R.append(r)
    X = np.stack(X).transpose(0, 2, 3, 1)
    y = np.array([float(r["updrs"]) for r in R]); speed = np.array([r["speed"] for r in R])
    coh = np.array([r["cohort"] for r in R]); subj = np.array([f'{r["cohort"]}:{r["subject"]}' for r in R])
    med = np.array([str(r.get("medication")) for r in R]); w = np.where(coh == "BMCLab", 5.0, 1.0)
    fold = group_kfold(subj, w, 5)
    prev = np.load(os.path.join(src, "twobranch_predictions.npz"), allow_pickle=False)
    assert np.allclose(prev["y"], y) and (prev["subj"] == subj).all() and (prev["fold"] == fold).all()
    p_speed_nn = prev["speed_only"]

    g = build_phase_graph(X, KINEMATIC_TREE, CFG, None); names = g.node_names
    pidx = {tuple(p): i for i, p in enumerate(g.pairs)}; ERP, erp_names = [], []
    for c in PAIRS:
        a, b = CONCEPTS[c]; e = g.edge[:, pidx[tuple(sorted((names.index(a), names.index(b))))]]
        cs, sn = e[:, 0].mean(-1), e[:, 1].mean(-1)
        ERP += [np.sqrt(cs ** 2 + sn ** 2), cs, e[:, 2].std(-1)]; erp_names += [f"{c}:plv", f"{c}:cos", f"{c}:dr_sd"]
    ERP = np.stack(ERP, 1); CL = np.array([[r[k] for k in CLIN] for r in R], float)
    print("features", CL.shape, ERP.shape, round(time.time() - t0), "s", flush=True)

    def zc(M):
        M = M.copy()
        for c in np.unique(coh):
            m = coh == c; M[m] = (M[m] - M[m].mean(0)) / (M[m].std(0) + 1e-9)
        return np.nan_to_num(M)
    CLz, ERPz = zc(CL), zc(ERP)
    SETS = {"speed": None, "speed+clinical": CLz, "speed+erp": ERPz, "speed+clinical+erp": np.hstack([CLz, ERPz])}
    res = {"n_walks": int(len(y)), "n_subjects": int(len(np.unique(subj)))}

    # ---- 1. residual after speed -------------------------------------------------------
    P = {k: np.zeros(len(y)) for k in SETS}
    for k in range(5):
        tr, te = fold != k, fold == k
        _, knots = hinge_basis(speed[tr][:, None])
        for nm, C in SETS.items():
            lam = 1e-2 if C is None else 1e-2 + 0.5 * C.shape[1]
            b = median_reg(design(speed[tr], None if C is None else C[tr], knots), y[tr], w[tr], lam)
            P[nm][te] = np.clip(design(speed[te], None if C is None else C[te], knots) @ b, 0, 3)
    r1 = {"heldout": {nm: {**metrics(y, p, w), "per_fold_mae": [wmae(y[fold == k], p[fold == k], w[fold == k]) for k in range(5)]}
                      for nm, p in P.items()}}
    r1["heldout"]["speed_nn_from_twobranch"] = metrics(y, p_speed_nn, w)
    r1["delta_mae_vs_speed"] = {nm: {"delta": wmae(y, P[nm], w) - wmae(y, P["speed"], w),
                                     "ci95_subject_boot": subj_boot(subj, lambda i: wmae(y[i], P[nm][i], w[i]) - wmae(y[i], P["speed"][i], w[i]))}
                                for nm in SETS if nm != "speed"}
    # partial association, unit = subject x score x medication (as in checkpoint B1)
    resid = y - P["speed"]; unit = np.array([f"{s}|{v}|{m}" for s, v, m in zip(subj, y, med)])
    uu, inv = np.unique(unit, return_inverse=True)
    um = lambda v: np.bincount(inv, v) / np.bincount(inv)
    ucoh = np.array([coh[inv == i][0] for i in range(len(uu))]); rng = np.random.default_rng(1)
    rows = {}
    allf = list(zip(CLIN, CL.T)) + list(zip(erp_names, ERP.T))
    for nm, v in allf:
        vr = um(resid_on_speed(zc(v[:, None])[:, 0], speed, coh)); rr = um(resid)
        rho = spearman(vr, rr); null = []
        for _ in range(2000):
            q = rr.copy()
            for c in np.unique(ucoh):
                m = np.where(ucoh == c)[0]; q[m] = q[rng.permutation(m)]
            null.append(spearman(vr, q))
        rows[nm] = {"rho": rho, "p": float((np.abs(null) >= abs(rho)).mean() + 1 / 2001)}
    adj = holm([rows[n]["p"] for n, _ in allf])
    for (n, _), a in zip(allf, adj): rows[n]["p_holm"] = a
    r1["partial_spearman_vs_speed_residual"] = rows; r1["n_units"] = int(len(uu))
    res["1_residual_after_speed"] = r1; print("check 1 done", round(time.time() - t0), "s", flush=True)

    # ---- 2. BMCLab on/off within person ------------------------------------------------
    m = (coh == "BMCLab") & np.isin(med, ["on", "off", "ON", "OFF", "On", "Off"])
    off = np.char.lower(med[m]) == "off"; s_ = subj[m]; both = [u for u in np.unique(s_) if len(set(off[s_ == u])) == 2]
    keep = np.isin(s_, both); off, s_ = off[keep], s_[keep]; idx = np.where(m)[0][keep]
    S = np.array([[u == v for v in both] for u in s_], float)

    def med_effect(v, offv):
        A = np.column_stack([S, (speed[idx] - speed[idx].mean()) / speed[idx].std(), offv])
        return np.linalg.lstsq(A, v, rcond=None)[0][-1]

    def raw_effect(v, offv):
        return np.linalg.lstsq(np.column_stack([S, offv]), v, rcond=None)[0][-1]
    r2 = {"n_subjects": len(both), "n_walks": int(len(idx))}
    rng = np.random.default_rng(2); flips = rng.integers(0, 2, (2000, len(both))).astype(bool)
    for nm, v in [("speed", speed)] + allf:
        vz = (v[idx] - v[idx].mean()) / (v[idx].std() + 1e-9)
        eff = med_effect(vz, off.astype(float)) if nm != "speed" else raw_effect(vz, off.astype(float))
        null = []
        for fl in flips:
            o2 = off.copy()
            for j, u in enumerate(both):
                if fl[j]: o2[s_ == u] = ~o2[s_ == u]
            null.append(med_effect(vz, o2.astype(float)) if nm != "speed" else raw_effect(vz, o2.astype(float)))
        r2[nm] = {"off_minus_on_sd": float(eff), "raw_off_minus_on_sd": float(raw_effect(vz, off.astype(float))),
                  "p_signflip": float((np.abs(null) >= abs(eff)).mean() + 1 / 2001)}
    adj = holm([r2[n]["p_signflip"] for n, _ in allf])
    for (n, _), a in zip(allf, adj): r2[n]["p_holm"] = a
    res["2_medication_within_person"] = r2; print("check 2 done", round(time.time() - t0), "s", flush=True)

    # ---- 3. leave one cohort out -------------------------------------------------------
    r3 = {}
    for c in np.unique(coh):
        tr, te = coh != c, coh == c
        _, knots = hinge_basis(speed[tr][:, None]); row = {"n": int(te.sum()), "score_counts": np.bincount(y[te].astype(int), minlength=4).tolist()}
        const = np.median(y[tr]); row["constant"] = wmae(y[te], np.full(te.sum(), const), w[te])
        for nm, C in SETS.items():
            lam = 1e-2 if C is None else 1e-2 + 0.5 * C.shape[1]
            b = median_reg(design(speed[tr], None if C is None else C[tr], knots), y[tr], w[tr], lam)
            row[nm] = wmae(y[te], np.clip(design(speed[te], None if C is None else C[te], knots) @ b, 0, 3), w[te])
        row["within_cohort_spearman_speed"] = spearman(speed[te], y[te])
        r3[c] = row
    res["3_leave_one_cohort_out"] = r3; print("check 3 done", round(time.time() - t0), "s", flush=True)

    # ---- 4. deferral on ambiguous speed cases ------------------------------------------
    ps, pc = P["speed"], P["speed+clinical+erp"]
    amb = np.abs(ps - (np.floor(ps) + 0.5)) < 0.15             # near a rounding boundary
    r4 = {"ambiguous_share": float(w[amb].sum() / w.sum())}
    for nm, mm in [("ambiguous", amb), ("clear", ~amb)]:
        r4[nm] = {"mae_speed": wmae(y[mm], ps[mm], w[mm]), "mae_speed+concepts": wmae(y[mm], pc[mm], w[mm]),
                  "acc_speed": float((w[mm] * (np.round(ps[mm]) == y[mm])).sum() / w[mm].sum()),
                  "acc_speed+concepts": float((w[mm] * (np.round(pc[mm]) == y[mm])).sum() / w[mm].sum())}
    push = pc - ps; truth = y - ps; mm = amb & (np.abs(push) > 0.05)
    r4["concepts_push_right_direction_share"] = float((w[mm] * (np.sign(push[mm]) == np.sign(truth[mm]))).sum() / w[mm].sum()) if mm.any() else None
    r4["n_pushed"] = int(mm.sum())
    r4["ci95_subject_boot"] = subj_boot(subj[mm], lambda i: float((w[mm][i] * (np.sign(push[mm][i]) == np.sign(truth[mm][i]))).sum() / w[mm][i].sum())) if mm.sum() > 20 else None
    # deferral curve: defer by speed ambiguity vs by speed/concept disagreement
    curve = {}
    for frac in [0.1, 0.2, 0.3]:
        for nm, score in [("speed_ambiguity", -np.abs(ps - (np.floor(ps) + 0.5))), ("disagreement", np.abs(push))]:
            cut = np.quantile(score, 1 - frac); kept = score < cut
            curve[f"{nm}@{frac}"] = wmae(y[kept], ps[kept], w[kept])
    r4["deferral_retained_mae"] = curve
    res["4_deferral"] = r4
    json.dump(res, open(out, "w"), indent=1); print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
