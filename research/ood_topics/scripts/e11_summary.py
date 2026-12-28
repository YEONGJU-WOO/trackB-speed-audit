"""E11 per-cohort verdicts from deep_valid outputs (PLAN.md E11). Usage: python -I e11_summary.py <stgcn.json> <tf.json> [extra.json ...]"""
import sys, json
rows = {}
for f, fam in zip(sys.argv[1:3], ["ST-GCN", "Transformer"]):
    C = json.load(open(f))["controlled"]
    for c, d in C.items():
        r = rows.setdefault(c, {"ERP_lag90": d["lag90"]["ERP"][0], "ERP_lag45": d["lag45"]["ERP"][0], "KIN_amp03": d["amp0.3"]["KIN"][0], "KIN_lag90": d["lag90"]["KIN"][0], "deep": {}})
        for k, nm in [("D4", "4"), ("D1max", "1max"), ("D4max", "4max")]:
            amp, lag = d["amp0.3"][k], d["lag90"][k]; erp = d["lag90"]["ERP"][0]
            if amp[0] < 0.75: v = "not judged"
            elif lag[0] <= 0.65 and erp - lag[0] >= 0.15: v = "misses timing"
            elif lag[0] >= 0.80: v = "catches timing"
            else: v = "partial"
            r["deep"][f"{fam[0]}{nm}"] = {"amp03": amp, "lag90": lag, "verdict": v}
for c, r in rows.items():
    judged = [x for x in r["deep"].values() if x["verdict"] != "not judged"]
    if not judged: r["cohort_verdict"] = "not judged (no deep detector passed the check)"
    elif any(x["verdict"] == "catches timing" for x in judged) or r["ERP_lag90"] < 0.80: r["cohort_verdict"] = "different from PD-GaM"
    elif all(x["verdict"] == "misses timing" for x in judged): r["cohort_verdict"] = "same as PD-GaM"
    else: r["cohort_verdict"] = "partial"
    print(c, r["cohort_verdict"], "| ERP lag90", r["ERP_lag90"], "| KIN amp0.3", r["KIN_amp03"])
    for k, x in r["deep"].items(): print("   ", k, "amp0.3", x["amp03"], "lag90", x["lag90"], x["verdict"])
json.dump(rows, open(sys.argv[2].replace("_tf.json", "_summary.json"), "w"), indent=1)
