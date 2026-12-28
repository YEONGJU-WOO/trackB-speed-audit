"""12/24 checkpoint B1: do the named PD gait concepts move with UPDRS 3.10?
Input: a JSON list of records {cohort, subject, walk, updrs, medication, <concept>: value}.
Unit of analysis = (cohort, subject, updrs, medication): walks are averaged inside a unit,
so one subject with many walks does not dominate. Features are z-scored within cohort
to remove site and capture differences.
Pass rule (fixed before seeing CARE-PD): at least 2 of the 3 primary concepts
(arm_swing_min, arm_swing_asym, pci) have a pooled Spearman rho in the expected
direction with permutation p < 0.05, AND the same sign in at least 3 of the cohorts
that have 2 or more score levels.
Usage: python -I checkpoint_b1.py records.json out.json"""
import json, sys, os
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from pd_concepts import EXPECTED, PRIMARY


def rank(x):
    o = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); r[o] = np.arange(len(x))
    xs = x[o]; i = 0
    while i < len(x):                      # average ties
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]: j += 1
        r[o[i:j + 1]] = (i + j) / 2; i = j + 1
    return r


def spearman(x, y):
    a, b = rank(np.asarray(x, float)), rank(np.asarray(y, float))
    a, b = a - a.mean(), b - b.mean(); d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


def units(records, feats):
    g = defaultdict(list)
    for r in records:
        if r.get("updrs") is None: continue
        g[(r["cohort"], r["subject"], r["updrs"], r.get("medication"))].append(r)
    U = []
    for (c, s, u, m), rs in g.items():
        row = dict(cohort=c, subject=s, updrs=float(u), medication=m, n_walks=len(rs))
        for f in feats:
            v = [r[f] for r in rs if r.get(f) is not None and np.isfinite(r[f])]
            row[f] = float(np.mean(v)) if v else np.nan
        U.append(row)
    return U


def zscore_within(U, f):
    out = np.full(len(U), np.nan); coh = np.array([u["cohort"] for u in U])
    v = np.array([u[f] for u in U], float)
    for c in set(coh):
        m = (coh == c) & np.isfinite(v)
        if m.sum() > 1: out[m] = (v[m] - v[m].mean()) / (v[m].std() + 1e-12)
    return out


def residualise(y, x, coh):
    y = y.copy()
    for c in set(coh):
        m = (coh == c) & np.isfinite(y) & np.isfinite(x)
        if m.sum() > 2:
            A = np.c_[np.ones(m.sum()), x[m]]; y[m] = y[m] - A @ np.linalg.lstsq(A, y[m], rcond=None)[0]
    return y


def perm_p(x, y, coh, sign, n=5000, seed=0):
    """one-sided, labels shuffled within cohort"""
    rng = np.random.default_rng(seed); obs = sign * spearman(x, y); hit = 0
    idx = {c: np.where(coh == c)[0] for c in set(coh)}
    for _ in range(n):
        yp = y.copy()
        for c, ii in idx.items(): yp[ii] = y[rng.permutation(ii)]
        hit += sign * spearman(x, yp) >= obs
    return (hit + 1) / (n + 1)


def analyse(records, n_perm=5000):
    feats = list(EXPECTED)
    U = units(records, feats); coh = np.array([u["cohort"] for u in U]); y = np.array([u["updrs"] for u in U])
    cohorts = sorted(c for c in set(coh) if len(set(y[coh == c])) >= 2)
    speed = zscore_within(U, "speed"); res = {}
    for f in feats:
        x = zscore_within(U, f); ok = np.isfinite(x); sgn = EXPECTED[f]
        r = dict(expected=("lower" if sgn < 0 else "higher") + " with worse gait",
                 rho_pooled=spearman(x[ok], y[ok]), p_one_sided=perm_p(x[ok], y[ok], coh[ok], sgn, n_perm))
        r["rho_by_cohort"] = {c: spearman(x[ok & (coh == c)], y[ok & (coh == c)]) for c in cohorts}
        r["n_cohorts_expected_sign"] = int(sum(sgn * v > 0 for v in r["rho_by_cohort"].values()))
        if f != "speed":
            ok2 = ok & np.isfinite(speed)
            r["rho_pooled_speed_adjusted"] = spearman(residualise(x, speed, coh)[ok2], y[ok2])
        r["mean_by_score"] = {str(int(s)): float(np.nanmean(x[ok & (y == s)])) for s in sorted(set(y[ok]))}
        res[f] = r
    need = min(3, len(cohorts))
    passed = [f for f in PRIMARY if EXPECTED[f] * res[f]["rho_pooled"] > 0 and res[f]["p_one_sided"] < 0.05
              and res[f]["n_cohorts_expected_sign"] >= need]
    summary = dict(n_units=len(U), n_subjects=len({(u["cohort"], u["subject"]) for u in U}),
                   units_per_score={str(int(s)): int((y == s).sum()) for s in sorted(set(y))},
                   cohorts_used=cohorts, primary_passed=passed, checkpoint_pass=len(passed) >= 2)
    return summary, res


if __name__ == "__main__":
    recs = json.load(open(sys.argv[1])); summary, res = analyse(recs)
    json.dump(dict(summary=summary, concepts=res), open(sys.argv[2], "w"), indent=1)
    print(json.dumps(summary, indent=1))
    for f, r in res.items():
        print(f"{f:20s} rho={r['rho_pooled']:+.3f} p={r['p_one_sided']:.4f} "
              f"cohorts_ok={r['n_cohorts_expected_sign']} adj={r.get('rho_pooled_speed_adjusted', float('nan')):+.3f}")
