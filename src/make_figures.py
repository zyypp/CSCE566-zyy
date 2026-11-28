"""Figures for the report (PDF, vector). Reads results/final_low_*.json and results/analysis.json."""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS_DIR, ROOT

FIG = os.path.join(ROOT, "report", "figs")
os.makedirs(FIG, exist_ok=True)
# validated categorical palette (fixed order) + distinct markers as secondary encoding
# blue family (user request), ordered by lightness; identity also carried by marker + line style
COL = {"HomoGPR": "#0b3d91", "GPRGNN-rn": "#3f84d1", "GCN": "#93bde6", "DeepWalk": "#a3a3a3"}
MRK = {"HomoGPR": "o", "GCN": "s", "GPRGNN-rn": "^", "DeepWalk": "D"}
LS = {"HomoGPR": "-", "GCN": "--", "GPRGNN-rn": "-.", "DeepWalk": ":"}
LBL = {"HomoGPR": "HomoGPR (ours)", "GCN": "GCN", "GPRGNN-rn": "GPRGNN", "DeepWalk": "DeepWalk"}
TXT, GRID = "#191919", "#d9d9d9"
plt.rcParams.update({"font.size": 7.5, "axes.edgecolor": "#999999", "axes.labelcolor": TXT, "xtick.color": TXT,
                     "ytick.color": TXT, "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif"})
KS = [2, 5, 10, 20]

# ---- Fig: low-label accuracy ----
fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.55), sharey=False)
for ax, name, title in zip(axes, ["cora", "citeseer"], ["Cora", "Citeseer"]):
    R = {k: json.load(open(f"{RESULTS_DIR}/final_low_{name}_k{k}.json")) for k in KS}
    for m in ["DeepWalk", "GCN", "GPRGNN-rn", "HomoGPR"]:
        ax.plot(KS, [R[k][m]["acc"] for k in KS], color=COL[m], marker=MRK[m], ls=LS[m], ms=3.5,
                lw=1.8 if m == "HomoGPR" else 1.3,
                label=LBL[m], zorder=3 if m == "HomoGPR" else 2, markeredgecolor="white", markeredgewidth=0.4)
    ax.set_xscale("log"); ax.set_xticks(KS); ax.set_xticklabels(KS); ax.minorticks_off()
    ax.set_title(title, fontsize=8, color=TXT, pad=2); ax.set_xlabel("labels per class")
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
axes[0].set_ylabel("test accuracy")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 1.06),
           handlelength=1.6, columnspacing=0.9)
fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.8)
fig.savefig(f"{FIG}/lowlabel.pdf", bbox_inches="tight"); plt.close(fig)

# ---- Fig: gate vs true homophily ----
A = json.load(open(f"{RESULTS_DIR}/analysis.json"))
fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.75))
names = ["0-.25", ".25-.5", ".5-.75", ".75-1"]
xs = range(4)
# both lines are HomoGPR's gate -> HomoGPR colour; datasets told apart by marker + line style
DS = {"cora": ("Cora", "o", "-"), "citeseer": ("Citeseer", "s", "--")}
ax = axes[0]
for name, (t, mk, ls) in DS.items():
    b = A[name]["gate"]["bins"]
    ax.errorbar([x + (-0.08 if name == "cora" else 0.08) for x in xs], [v["beta_mean"] for v in b],
                yerr=[v["beta_std"] for v in b], color=COL["HomoGPR"], marker=mk, ls=ls, ms=3.5, lw=1.4, capsize=1.5,
                elinewidth=0.7, label=f"{t} ($\\rho$={A[name]['gate']['spearman_mean']:.2f})",
                markeredgecolor="white", markeredgewidth=0.5)
ax.set_xticks(list(xs)); ax.set_xticklabels(names, fontsize=6); ax.set_ylim(0, 1.0)
ax.set_ylabel(r"gate $\beta_v$"); ax.set_xlabel("true node homophily")
ax.legend(frameon=False, fontsize=5.8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, handlelength=2.2)
ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.text(-0.32, -0.36, "(a)", transform=ax.transAxes, fontsize=7.5, color=TXT)
ax = axes[1]
b = A["citeseer"]["gate"]["bins"]
w = 0.26
for i, (m, key) in enumerate([("GCN", "acc_gcn"), ("GPRGNN-rn", "acc_gpr"), ("HomoGPR", "acc_homogpr")]):
    ax.bar([x + (i - 1) * (w + 0.02) for x in xs], [v[key] for v in b], width=w, color=COL[m], label=LBL[m],
           edgecolor="white", linewidth=0.6)
ax.set_xticks(list(xs)); ax.set_xticklabels(names, fontsize=5.2)
ax.set_ylim(0, 1.0); ax.set_ylabel("Citeseer test acc."); ax.set_xlabel("true node homophily")
ax.legend(frameon=False, fontsize=5.8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.0,
          columnspacing=0.8)
ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.text(-0.32, -0.36, "(b)", transform=ax.transAxes, fontsize=7.5, color=TXT)
fig.tight_layout(w_pad=0.8)
fig.savefig(f"{FIG}/gate.pdf", bbox_inches="tight"); plt.close(fig)
print("saved", os.listdir(FIG))
