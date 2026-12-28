"""E9 diagnostic (no lag shifts): how visible is the amp-0.3 arm change in each cohort?
Univariate AUROC of left upper-arm / forearm amplitude (clean vs amp-0.3) and the arm's share of body motion.
Usage: CAREPD_DIR=<dir> python -I arm_diag.py <erp_ood_deep_check.py>"""
import os, sys
src = open(sys.argv[1]).read(); cut = src.index("# %% [markdown]\n# ## Part 1")
os.environ.setdefault("SMOKE", "0"); G = {"__name__": "nb"}; exec(compile(src[:cut], sys.argv[1], "exec"), G)
np, auc, to_X, perturb, WALKS, segment_signals, BONES, BNAMES = (G[k] for k in ["np", "auc", "to_X", "perturb", "WALKS", "segment_signals", "BONES", "BNAMES"])
def is_ref(c, r): return (r["updrs"] is not None and int(r["updrs"]) == 0) if c == "PD-GaM" else str(r["other"]) == "healthy-control"
for c in ["DNE", "PD-GaM"]:
    ref = [w for w in WALKS[c] if is_ref(c, w[1])]
    marg = int(np.ceil(max(2 * 60.0 / r["cadence"] * r["fps"] for _, r in ref) * 0.25)) + 1
    ref = [w for w in ref if len(w[0]) - 2 * marg >= 32]
    X0 = to_X([P[marg:len(P) - marg] for P, _ in ref]); X3 = to_X([perturb(P, r, "amp", 0.3, marg) for P, r in ref])
    s0, refd = segment_signals(X0, BONES, None); s3, _ = segment_signals(X3, BONES, refd)
    a0, a3 = s0.std(-1), s3.std(-1)
    # wrist excursion relative to collar, in leg lengths
    def wrist(X): rel = X[:, 20] - X[:, 13]; return np.linalg.norm(rel - rel.mean(-1, keepdims=True), axis=1).std(-1)
    w0, w3 = wrist(X0), wrist(X3)
    print(c, "walks", len(ref), "frames after crop (median)", int(np.median([len(P) - 2 * marg for P, _ in ref])),
          {b: round(auc(a0[:, BNAMES.index(b)], a3[:, BNAMES.index(b)]) if False else 1 - auc(a3[:, BNAMES.index(b)], a0[:, BNAMES.index(b)]), 3) for b in ["16>18", "18>20"]},
          "L wrist excursion AUROC(clean>shrunk)", round(1 - auc(w3, w0), 3),
          "median L wrist excursion (m) clean", round(float(np.median(w0)), 3),
          "L upper-arm amp / mean leg amp", round(float(np.median(a0[:, BNAMES.index('16>18')] / a0[:, [BNAMES.index(b) for b in ['1>4', '2>5']]].mean(1))), 2))
