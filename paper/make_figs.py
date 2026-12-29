# Figures for the KDD submission. Reads only result files already in the project.
import json, sys, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
R = os.environ.get("RESEARCH_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research"))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs"); os.makedirs(out, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})

# Fig 1: speed share of each predictor's output, per cohort (6-fold), with CI
d = json.load(open(f"{R}/trackB_paper/audit/out/audit_deep3_6fold.json"))["predictors"]
d["motionagformer"] = json.load(open(f"{R}/trackB_paper/audit/out/audit_magf2_ft_6fold.json"))["predictors"]["motionagformer"]  # mirrored-joint rerun (primary)
cohorts = ["BMCLab", "PD-GaM", "T-SDU-PD", "3DGait"]
preds = [("T1_speed", "Speed (T1)", "#9aa0a6"), ("T2_speed_concepts", "Speed+concepts (T2)", "#5f6368"),
         ("motionbert", "MotionBERT", "#1a73e8"), ("potr", "POTR", "#e8710a"),
         ("motionagformer", "MotionAGFormer", "#188038")]
fig, ax = plt.subplots(figsize=(3.4, 2.1))
w = 0.16
for i, (k, lab, c) in enumerate(preds):
    a = d[k]["A1_A3"]
    y = np.array([a[co]["R2_speed"] for co in cohorts])
    lo = np.array([a[co]["R2_speed_ci"][0] for co in cohorts]); hi = np.array([a[co]["R2_speed_ci"][1] for co in cohorts])
    x = np.arange(4) + (i - 2) * w
    ax.bar(x, y, w, color=c, label=lab)
    ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="none", ecolor="k", elinewidth=0.6, capsize=1.5)
ax.axhline(0, color="k", lw=0.5)
ax.set_xticks(range(4)); ax.set_xticklabels(cohorts)
ax.set_ylabel(r"$R^2_{\mathrm{speed}}$ of output"); ax.set_ylim(-0.35, 1.05)
ax.legend(ncol=3, fontsize=6, columnspacing=0.8, handlelength=1.2, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(pad=0.3); fig.savefig(f"{out}/fig_speed_share.pdf")

# Fig 2: within-person slowing direction (existing SVG)
import cairosvg
cairosvg.svg2pdf(url=f"{R}/coordination_subtypes/out/figs_angles/G1_within_person_walk_speed_slope.svg", write_to=f"{out}/fig_slowing_direction.pdf")
cairosvg.svg2pdf(url=f"{R}/coordination_subtypes/out/figs_angles/A1_dne_pd_vs_hc_raw.svg", write_to=f"{out}/fig_dne_raw.pdf")
print("ok")
