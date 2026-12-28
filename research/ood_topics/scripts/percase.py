"""E7: per-patient explanations (see PLAN.md E7a-c).
Usage: python -I percase.py <trackB_out> <dne_out> <out_dir>"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from sklearn.covariance import LedoitWolf
from coupling_shift import load, perturb, CFG, CONCEPTS, resample_seq, KINEMATIC_TREE, build_phase_graph

PAIRS = list(CONCEPTS)                       # 17 named pairs
GT = {"bilat_uarm", "bilat_farm", "arm_trunk_L", "contra_armL_legR", "ipsi_armL_legL"}
LIMB = {"L_arm": {"16>18", "18>20"}, "R_arm": {"17>19", "19>21"}, "L_leg": {"1>4", "4>7"}, "R_leg": {"2>5", "5>8"}}
def limbs_of(p):
    allb = set().union(*LIMB.values()); out = [k for k, b in LIMB.items() if set(CONCEPTS[p]) & b]
    return out + (["trunk"] if any(x not in allb for x in CONCEPTS[p]) else [])
LIMBS = ["L_arm", "R_arm", "L_leg", "R_leg", "trunk"]
PL = {p: [l for l in LIMBS if l in limbs_of(p)] for p in PAIRS}


def feats(seqs, ref=None):
    """(N,17,4): plv, cos, sin, dr_sd per named pair; plus mean phase angle (deg)."""
    X = np.stack([resample_seq(P, CFG.resample_T) for P in seqs]).transpose(0, 2, 3, 1)
    g = build_phase_graph(X, KINEMATIC_TREE, CFG, ref); names = g.node_names
    pidx = {tuple(p): i for i, p in enumerate(g.pairs)}; out = []
    for c in PAIRS:
        a, b = CONCEPTS[c]; i, j = names.index(a), names.index(b)
        e = g.edge[:, pidx[tuple(sorted((i, j)))]]; sgn = 1.0 if i < j else -1.0   # dphi = phi_a - phi_b
        cs, sn = e[:, 0].mean(-1), sgn * e[:, 1].mean(-1)
        out.append(np.stack([np.hypot(cs, sn), cs, sn, e[:, 2].std(-1)], 1))
    return g.ref, np.stack(out, 1)


class PairRef:
    """reference model: per-pair Mahalanobis, z of log1p(score) relative to a calibration set."""
    def __init__(s, Ftr, Fcal=None):
        s.m = []
        for k in range(len(PAIRS)):
            Z = Ftr[:, k]; mu, sd = Z.mean(0), Z.std(0) + 1e-9; lw = LedoitWolf().fit((Z - mu) / sd); s.m.append((mu, sd, lw))
        c = s.raw(Ftr if Fcal is None else Fcal); s.cm, s.cs = c.mean(0), c.std(0) + 1e-9
        s.ang = np.degrees(np.arctan2(Ftr[:, :, 2].mean(0), Ftr[:, :, 1].mean(0)))
        s.plv_mu, s.plv_sd = Ftr[:, :, 0].mean(0), Ftr[:, :, 0].std(0) + 1e-9
        s.dr_mu, s.dr_sd = Ftr[:, :, 3].mean(0), Ftr[:, :, 3].std(0) + 1e-9
        s.ang_sd = np.degrees(np.sqrt(-2 * np.log(np.clip(np.hypot(Ftr[:, :, 2].mean(0), Ftr[:, :, 1].mean(0)), 1e-6, 1))))
    def raw(s, F): return np.log1p(np.stack([lw.mahalanobis((F[:, k] - mu) / sd) for k, (mu, sd, lw) in enumerate(s.m)], 1))
    def z(s, F): return (s.raw(F) - s.cm) / s.cs
    def how(s, F):
        dang = (np.degrees(np.arctan2(F[:, :, 2], F[:, :, 1])) - s.ang + 180) % 360 - 180
        return dang, dang / np.maximum(s.ang_sd, 1.0), (F[:, :, 0] - s.plv_mu) / s.plv_sd, (F[:, :, 3] - s.dr_mu) / s.dr_sd
    def limb(s, Z): return np.stack([Z[:, [k for k, p in enumerate(PAIRS) if l in PL[p]]].mean(1) for l in LIMBS], 1)


def e7a(walks, name, nsplit):
    sid = np.array([r["subject"] for _, r in walks])
    marg = int(np.ceil(max(2 * 60.0 / r["cadence"] * r["fps"] for _, r in walks) * 0.25)) + 1
    ok = [i for i, (P, _) in enumerate(walks) if len(P) - 2 * marg >= 32]; walks = [walks[i] for i in ok]; sid = sid[ok]
    gt = np.array([p in GT for p in PAIRS]); rng = np.random.default_rng(0); acc = {}
    for _ in range(nsplit):
        u = np.unique(sid); tr = set(rng.permutation(u)[: int(.7 * len(u))]); trm = np.isin(sid, list(tr))
        clean = [P[marg:len(P) - marg] for P, _ in walks]; te = [w for w, m in zip(walks, trm) if not m]
        ref, Ftr = feats([c for c, m in zip(clean, trm) if m]); _, Fte = feats([c for c, m in zip(clean, trm) if not m], ref)
        R = PairRef(Ftr, Fte); tot_in = R.z(Fte).mean(1)
        for s in [("lag", 45), ("lag", 90), ("amp", 0.3)]:
            _, Fs = feats([perturb(P, r, *s, marg) for P, r in te], ref); Z = R.z(Fs); key = f"{s[0]}{s[1]}"
            flag = Z.mean(1) > np.quantile(tot_in, .95)
            order = np.argsort(-Z, 1); top1 = gt[order[:, 0]]; top3 = gt[order[:, :3]].any(1)
            limb_top = np.array(LIMBS)[np.argmax(R.limb(Z), 1)] == "L_arm"
            dang, dangz, dplv, _ = R.how(Fs); kbest = np.array([max(np.where(gt)[0], key=lambda k: Z[i, k]) for i in range(len(Z))])
            phase_says = np.abs(dangz[np.arange(len(Z)), kbest]) > np.abs(dplv[np.arange(len(Z)), kbest])
            d = acc.setdefault(key, {k: [] for k in ["top1", "top3", "limb_top1", "top1_flagged", "limb_top1_flagged", "how_phase", "flag_rate", "intra_arm_L_rank"]})
            d["top1"].append(top1.mean()); d["top3"].append(top3.mean()); d["limb_top1"].append(limb_top.mean())
            d["top1_flagged"].append(top1[flag].mean() if flag.any() else np.nan); d["limb_top1_flagged"].append(limb_top[flag].mean() if flag.any() else np.nan)
            d["how_phase"].append(phase_says.mean()); d["flag_rate"].append(flag.mean())
            d["intra_arm_L_rank"].append(float(np.mean(np.argsort(order, 1)[:, PAIRS.index("intra_arm_L")] + 1)))
    res = {k: {m: round(float(np.nanmean(v)), 3) for m, v in d.items()} for k, d in acc.items()}
    print("E7a", name, json.dumps(res), flush=True); return res


def spearman_rows(A, B):
    ra, rb = np.argsort(np.argsort(A, 1), 1), np.argsort(np.argsort(B, 1), 1)
    ra = ra - ra.mean(1, keepdims=True); rb = rb - rb.mean(1, keepdims=True)
    return (ra @ rb.T) / np.outer(np.linalg.norm(ra, axis=1), np.linalg.norm(rb, axis=1))


def e7b(ref_walks, grp_walks, name, leave_out, min_walks=4, reps=20):
    """profiles of each person's walks against a reference (leave-person-out if leave_out)."""
    allw = ref_walks + grp_walks; seg_ref, _ = feats([P for P, _ in ref_walks])
    _, Fref = feats([P for P, _ in ref_walks], seg_ref); _, Fg = feats([P for P, _ in grp_walks], seg_ref)
    sref = np.array([r["subject"] for _, r in ref_walks]); sg = np.array([r["subject"] for _, r in grp_walks])
    persons = [u for u in np.unique(sg) if (sg == u).sum() >= min_walks]
    Z = np.zeros((len(grp_walks), len(PAIRS))); HOW = {}
    R_all = PairRef(Fref)
    for u in persons:
        R = PairRef(Fref[sref != u]) if (leave_out and (sref == u).any()) else R_all
        m = sg == u; Z[m] = R.z(Fg[m]); HOW[u] = R.how(Fg[m])
    rng = np.random.default_rng(5); within, between, ident = [], [], []
    for _ in range(reps):
        A, B = [], []
        for u in persons:
            idx = rng.permutation(np.where(sg == u)[0]); h = len(idx) // 2
            A.append(np.median(Z[idx[:h]], 0)); B.append(np.median(Z[idx[h:]], 0))
        S = spearman_rows(np.array(A), np.array(B)); n = len(persons)
        within.append(np.mean(np.diag(S))); between.append(S[~np.eye(n, dtype=bool)].mean()); ident.append(np.mean(np.argmax(S, 1) == np.arange(n)))
    res = {"n_persons": len(persons), "within": round(float(np.mean(within)), 3), "between": round(float(np.mean(between)), 3),
           "diff": round(float(np.mean(within) - np.mean(between)), 3), "identification": round(float(np.mean(ident)), 3),
           "chance": round(1 / max(len(persons), 1), 3)}
    print("E7b", name, res, flush=True)
    return res, persons, Z, sg, HOW


def main(tb, dne, outdir):
    os.makedirs(outdir, exist_ok=True)
    D = load(dne, lambda r: True); G = load(tb, lambda r: r["cohort"] == "PD-GaM" and r.get("updrs") is not None)
    hc = [w for w in D if w[1].get("other") == "healthy-control"]; g0 = [w for w in G if w[1]["updrs"] == 0]
    res = {"E7a": {"DNE_healthy": e7a(hc, "DNE", 10), "PDGaM_updrs0": e7a(g0, "PD-GaM", 5)}, "E7b": {}}
    cases = {}
    for nm, ref, grp, lo in [("DNE_parkinson", hc, [w for w in D if w[1].get("other") == "parkinson"], False),
                             ("DNE_other", hc, [w for w in D if w[1].get("other") == "other-diseases"], False),
                             ("PDGaM_updrs1plus", g0, [w for w in G if w[1]["updrs"] >= 1], True),
                             ("DNE_healthy_control(LPO)", hc, hc, True)]:
        r, persons, Z, sg, HOW = e7b(ref, grp, nm, lo); res["E7b"][nm] = r
        if nm in ("DNE_parkinson", "PDGaM_updrs1plus"):
            m2 = np.array([True if nm.startswith("DNE") else w[1]["updrs"] >= 2 for w in grp])
            cand = [u for u in persons if (m2 & (sg == u)).sum() >= 2]
            score = {u: float(Z[(sg == u) & m2].mean()) for u in cand}
            qs = np.quantile(list(score.values()), [.9, .75, .5]); picks = []
            for q in qs:
                u = min((x for x in score if x not in picks), key=lambda x: abs(score[x] - q)); picks.append(u)
            for u in picks:
                m = (sg == u) & m2; idx = np.where(sg == u)[0]; sel = np.isin(idx, np.where(m)[0])
                dang, dangz, dplv, ddr = HOW[u]
                cases[f"{nm}:{u}"] = {"n_walks": int(m.sum()), "mean_overall_z": score[u],
                                      "pair_z": dict(zip(PAIRS, np.median(Z[m], 0).round(2).tolist())),
                                      "phase_shift_deg": dict(zip(PAIRS, np.median(dang[sel], 0).round(1).tolist())),
                                      "phase_shift_z": dict(zip(PAIRS, np.median(dangz[sel], 0).round(2).tolist())),
                                      "plv_z": dict(zip(PAIRS, np.median(dplv[sel], 0).round(2).tolist())),
                                      "dr_sd_z": dict(zip(PAIRS, np.median(ddr[sel], 0).round(2).tolist()))}
    res["E7c_cases"] = cases
    json.dump(res, open(os.path.join(outdir, "percase.json"), "w"), indent=1)
    print(json.dumps({k: {"top3": sorted(v["pair_z"].items(), key=lambda t: -t[1])[:3]} for k, v in cases.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
