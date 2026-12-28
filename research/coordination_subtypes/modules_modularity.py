"""Deviation from PLAN.md (added 2026-12-18 after the pre-specified eigengap rule gave k = 1 for all 216 units):
joint modules per unit by exact maximum Newman modularity on the 10x10 PLV matrix (all 115,975 set partitions
of the 10 signals). k = number of modules of the best partition. Same gate as PLAN 3 (odd/even-window
reliability: weighted kappa >= 0.4 and permutation p < 0.05) before any clinical reading; same C1-C4 tests.
Usage: OMP_NUM_THREADS=1 python3 -I modules_modularity.py out/units.npz out/modules_modularity.json"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import coord_features as cf
from analysis import clinical, wkappa, rank, holm

N = len(cf.SIG); IU = np.triu_indices(N, 1)


def all_partitions(n):
    out = []
    def rec(i, lab, m):
        if i == n: out.append(lab.copy()); return
        for c in range(m + 1):
            lab[i] = c; rec(i + 1, lab, max(m, c + 1) if c == m else m)
    rec(0, [0] * n, 0); return np.array(out, np.int8)


PARTS = all_partitions(N); SAME = (PARTS[:, IU[0]] == PARTS[:, IU[1]]).astype(np.float32); KP = PARTS.max(1) + 1


def best(Ws):
    """Ws: (u, N, N) PLV. Returns best partition index per unit and its modularity."""
    B = []
    for W in Ws:
        W = W.copy(); np.fill_diagonal(W, 0); s = W.sum(1); m2 = s.sum(); Bm = W - np.outer(s, s) / m2
        B.append(2 * Bm[IU] / m2)                       # off-diagonal pairs counted twice; diagonal terms are constant
    Q = SAME @ np.array(B, np.float32).T                # (partitions, units)
    i = np.argmax(Q, 0); return i, Q[i, np.arange(len(Ws))]


def ari(a, b):
    def comb(x): return x * (x - 1) / 2
    ua, ia = np.unique(a, return_inverse=True); ub, ib = np.unique(b, return_inverse=True); T = np.zeros((len(ua), len(ub))); np.add.at(T, (ia, ib), 1)
    s = comb(T).sum(); sa = comb(T.sum(1)).sum(); sb = comb(T.sum(0)).sum(); e = sa * sb / comb(len(a)); mx = (sa + sb) / 2
    return float((s - e) / (mx - e)) if mx != e else 1.0


def main(src, outp):
    D = dict(np.load(src, allow_pickle=False)); meta = json.loads(str(D.pop("meta"))); rng = np.random.default_rng(0)
    M = {"coh": np.array([m["cohort"] for m in meta]), "grp": np.array([m["group"] for m in meta]), "med": np.array([m["med"] for m in meta]),
         "person": np.array([f'{m["cohort"]}|{m["subject"]}' for m in meta]), "updrs": np.array([m["updrs"] for m in meta], float),
         "speed": np.array([m["speed"] for m in meta]), "cadence": np.array([m["cadence"] for m in meta]), "n_win": np.array([m["n_win"] for m in meta])}
    idx, Q = best(D["plv"]); K = KP[idx].astype(int); res = {"n_units": len(K), "k_counts": {int(k): int(np.sum(K == k)) for k in np.unique(K)},
                                                              "modularity_median": round(float(np.median(Q)), 4)}
    res["k_by_cohort"] = {c: {int(k): int(np.sum((K == k) & (M["coh"] == c))) for k in np.unique(K)} for c in np.unique(M["coh"])}
    res["k_by_dne_group"] = {g: {int(k): int(np.sum((K == k) & (M["grp"] == g))) for k in np.unique(K)} for g in ("healthy-control", "parkinson", "other-diseases")}
    parts = {}
    for i in idx:
        lab = PARTS[i]; key = " | ".join(sorted(("+".join(cf.SIG[j] for j in range(N) if lab[j] == c) for c in np.unique(lab))))
        parts[key] = parts.get(key, 0) + 1
    res["top_partitions"] = sorted(parts.items(), key=lambda t: -t[1])[:10]
    co = np.mean([(PARTS[i][:, None] == PARTS[i][None]) for i in idx], 0); res["co_membership"] = np.round(co, 2).tolist()
    # reliability
    ok = M["n_win"] >= 4; ia, _ = best(D["plv_half"][ok, 0]); ib, _ = best(D["plv_half"][ok, 1]); ka, kb = KP[ia].astype(int), KP[ib].astype(int)
    kmax = int(max(ka.max(), kb.max())); kap = wkappa(ka, kb, kmax); null = np.array([wkappa(ka, rng.permutation(kb), kmax) for _ in range(2000)])
    aris = np.array([ari(PARTS[a], PARTS[b]) for a, b in zip(ia, ib)]); perm = rng.permutation(len(ib))
    nari = np.array([ari(PARTS[a], PARTS[b]) for a, b in zip(ia, ib[perm])])
    res["reliability"] = {"n_units": int(ok.sum()), "exact_k_agreement": round(float(np.mean(ka == kb)), 3), "weighted_kappa": round(kap, 3),
                          "perm_p": float((1 + np.sum(null >= kap)) / 2001), "null_kappa_95": round(float(np.percentile(null, 95)), 3),
                          "partition_ARI_same_person_median": round(float(np.median(aris)), 3), "partition_ARI_other_person_median": round(float(np.median(nari)), 3)}
    res["reliability"]["PASS"] = bool(kap >= 0.4 and res["reliability"]["perm_p"] < 0.05)
    def rho(v): return round(float(np.corrcoef(rank(K), rank(v))[0, 1]), 3)
    res["confound_spearman"] = {"speed": rho(M["speed"]), "cadence": rho(M["cadence"]), "n_windows": rho(M["n_win"]), "modularity_Q": rho(Q)}
    Kr = np.zeros(len(K))
    for c in np.unique(M["coh"]):
        m = M["coh"] == c; X = np.column_stack([np.ones(m.sum()), M["speed"][m], M["cadence"][m]]); Kr[m] = K[m] - X @ np.linalg.lstsq(X, K[m].astype(float), rcond=None)[0]
    res["clinical_raw_k"] = clinical(K.astype(float), M, rng, False); res["clinical_residual_k"] = clinical(Kr, M, rng, False)
    res["mean_k"] = {"dne": {g: round(float(K[(M["coh"] == "DNE") & (M["grp"] == g)].mean()), 3) for g in ("healthy-control", "parkinson", "other-diseases")},
                     "bmclab_off": round(float(K[(M["coh"] == "BMCLab") & (M["med"] == "off")].mean()), 3), "bmclab_on": round(float(K[(M["coh"] == "BMCLab") & (M["med"] == "on")].mean()), 3)}
    json.dump(res, open(outp, "w"), indent=1, ensure_ascii=False)
    json.dump([{"cohort": m["cohort"], "subject": m["subject"], "med": m["med"], "k_modularity": int(k), "partition": PARTS[i].tolist()} for m, k, i in zip(meta, K, idx)],
              open(os.path.splitext(outp)[0] + "_units.json", "w"))
    print(json.dumps({k: res[k] for k in ("k_counts", "reliability", "confound_spearman", "mean_k", "top_partitions")}, indent=1))
    for nm in ("clinical_raw_k", "clinical_residual_k"): print(nm, {k: (round(v["p"], 4), v["holm"]) for k, v in res[nm].items()})


if __name__ == "__main__":
    main(*sys.argv[1:3])
