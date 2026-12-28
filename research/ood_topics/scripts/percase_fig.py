"""E7c figure: per-patient profiles. Usage: python -I percase_fig.py <percase.json> <out.png>"""
import sys, json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = json.load(open(sys.argv[1]))["E7c_cases"]
NICE = {"bilat_thigh": "thigh L-R", "bilat_shank": "shank L-R", "bilat_uarm": "upper arm L-R", "bilat_farm": "forearm L-R",
        "intra_leg_L": "L thigh-shank", "intra_leg_R": "R thigh-shank", "intra_arm_L": "L upper-forearm", "intra_arm_R": "R upper-forearm",
        "trunk_seg": "lower-upper trunk", "pelvis_thorax": "pelvis-thorax", "arm_trunk_L": "L arm-trunk", "arm_trunk_R": "R arm-trunk",
        "contra_armL_legR": "L arm-R leg", "contra_armR_legL": "R arm-L leg", "ipsi_armL_legL": "L arm-L leg", "ipsi_armR_legR": "R arm-R leg", "head_trunk": "head-trunk"}
pairs = list(NICE); NEG, POS, BAND, TXT, TXT2 = "#257de0", "#ec4647", "#efefef", "#191919", "#666666"
cases = list(d.items()); fig, axes = plt.subplots(len(cases), 3, figsize=(14, 3.1 * len(cases)), sharey=True)
for r, (name, c) in enumerate(cases):
    top = sorted(pairs, key=lambda p: -c["pair_z"][p])[:3]
    for k, (key, lab) in enumerate([("phase_shift_z", "phase shift vs reference (z; + = first segment leads more)"),
                                    ("plv_z", "coupling strength PLV vs reference (z; - = looser)"),
                                    ("dr_sd_z", "spread of phase-distance difference (z; + = more irregular)")]):
        ax = axes[r, k]; v = np.array([c[key][p] for p in pairs]); y = np.arange(len(pairs))[::-1]
        ax.axvspan(-1.645, 1.645, color=BAND, zorder=0)
        ax.barh(y, v, height=0.6, color=[POS if x > 0 else NEG for x in v], zorder=2)
        ax.axvline(0, color=TXT2, lw=0.8, zorder=1)
        ax.set_yticks(y); ax.set_yticklabels([NICE[p] for p in pairs], fontsize=8, color=TXT)
        for t, p in zip(ax.get_yticklabels(), pairs): t.set_fontweight("bold" if p in top else "normal")
        lim = max(4, np.abs(v).max() * 1.1); ax.set_xlim(-lim, lim)
        for s in ["top", "right"]: ax.spines[s].set_visible(False)
        ax.tick_params(axis="x", labelsize=8, colors=TXT2); ax.set_xlabel(lab, fontsize=8, color=TXT2)
        if k == 0:
            grp, pid = name.split(":")
            ax.set_title(f"{grp.replace('_', ' ')}  person {pid}  ({c['n_walks']} walks, overall z {c['mean_overall_z']:.1f})",
                         fontsize=9, loc="left", color=TXT)
fig.text(0.01, 0.003, "Gray band: 5-95% of the reference (DNE healthy controls; PD-GaM UPDRS-0 walks of other persons). "
         "Bold: the person's 3 most deviating pairs. Medians over the person's walks.", fontsize=7.5, color=TXT2)
fig.tight_layout(rect=(0, 0.015, 1, 1)); fig.savefig(sys.argv[2], dpi=150); print("saved", sys.argv[2])
