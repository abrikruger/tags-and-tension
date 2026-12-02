"""Three main figures for the tissue study. Reads main_results.pkl and matched_results.pkl."""
import pickle, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tissue_memory_model import FRESH, HIST_NAMES, summ

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8a8984", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e",
                     "ytick.color": "#52514e", "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6})
COL = {"rate": "#2a78d6", "landscape": "#eb6834", "none": "#8a8984"}
NAME = {"rate": "Rate memory", "landscape": "Landscape memory", "none": "No memory"}
main = pickle.load(open("main_results.pkl", "rb")); matched = pickle.load(open("matched_results.pkl", "rb"))

def pooled(mech, vi, mj, ex):
    T = np.concatenate([main[(mech, dev)][0][(vi, mj, ex)][0] for dev, _ in FRESH])
    return np.nanmean(T), np.nanstd(T)

# ---------------- Figure 1: memory intervention
conds = [("young", "young", "Young state,\nown memory"), ("young", "long stable", "Young state,\nlong-stable memory"),
         ("long stable", "long stable", "Long-stable state,\nown memory"), ("long stable", "young", "Long-stable state,\nyoung memory"),
         ("long stable", "reset", "Long-stable state,\nmemory reset")]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
for ax, ex, title in zip(axes, ("resistance", "influence"),
                         ("Resistance: steps until half the patch is lost", "Influence: steps until half the host converts")):
    x = np.arange(len(conds))
    for j, mech in enumerate(("rate", "landscape")):
        mu, sd = zip(*[pooled(mech, vi, mj, ex) for vi, mj, _ in conds])
        ax.errorbar(x + (j - 0.5) * 0.18, mu, yerr=sd, fmt="o", ms=7, color=COL[mech], ecolor=COL[mech],
                    elinewidth=1.5, capsize=0, label=NAME[mech], mec="white", mew=1.2, zorder=3)
    nm, _ = pooled("none", "long stable", "long stable", ex)
    ax.axhline(nm, color=COL["none"], lw=1.5, ls="--", zorder=1)
    ax.text(-0.35, nm, "no memory", color="#52514e", va="bottom", ha="left", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([c[2] for c in conds], fontsize=8.5)
    ax.set_title(title, fontsize=11, loc="left"); ax.set_ylabel("steps (mean ± SD, 60 runs)")
    ax.grid(axis="x", visible=False)
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 0.99))
fig.suptitle("Figure 1. The outcome follows the stored memory when it is moved, and disappears when it is removed",
             x=0.01, ha="left", fontsize=11.5, fontweight="bold")
fig.tight_layout(); fig.savefig("fig1_memory_intervention.png", dpi=200)

# ---------------- Figure 2: resistance vs influence
LABELS = {("rate", "young"): ("young", 0.0, -0.75, "center"), ("rate", "recent switch"): ("recent switch", 0.0, 0.5, "center"),
          ("rate", "disrupted"): ("disrupted", 0.03, -0.75, "left"), ("rate", "long stable"): ("long stable", 0.0, -0.8, "center"),
          ("landscape", "young"): ("young", 0.04, 0.3, "left"), ("landscape", "recent switch"): ("recent switch", 0.04, 0.3, "left"),
          ("landscape", "long stable"): ("long stable and disrupted (same point)", -0.03, 0.35, "right"),
          ("landscape", "disrupted"): (None, 0, 0, "left")}
fig, ax = plt.subplots(figsize=(7.2, 5))
for mech in ("rate", "landscape"):
    for h in HIST_NAMES:
        rg, ig = [], []
        for dev, _ in FRESH:
            mat = main[(mech, dev)][0]
            rg.append(summ(mat[(h, h, "resistance")][0])["mean"] / summ(mat[(h, "reset", "resistance")][0])["mean"])
            ig.append(summ(mat[(h, "reset", "influence")][0])["mean"] / summ(mat[(h, h, "influence")][0])["mean"])
        ax.scatter(np.mean(rg), 100 * (np.mean(ig) - 1), s=70, color=COL[mech], edgecolor="white", lw=1.5, zorder=3,
                   label=NAME[mech] if h == "young" else None)
        lab, dx, dy, ha = LABELS[(mech, h)]
        if lab:
            ax.annotate(lab, (np.mean(rg) + dx, 100 * (np.mean(ig) - 1) + dy), fontsize=8.5, color="#52514e", ha=ha)
ax.axhline(0, color="#8a8984", lw=1); ax.axvline(1, color="#8a8984", lw=1)
ax.set_xlabel("resistance gain (time with memory ÷ time with memory reset)")
ax.set_ylabel("influence gain (% faster host conversion vs reset)")
ax.set_xlim(0.7, 2.45); ax.legend(frameon=False, loc="upper left")
ax.set_title("Figure 2. Memory buys much more resistance than influence\n(mechanisms matched on long-stable resistance; 3 fresh setups)",
             loc="left", fontsize=11, fontweight="bold")
fig.tight_layout(); fig.savefig("fig2_resistance_vs_influence.png", dpi=200)

# ---------------- Figure 3: where it holds (matched within each condition)
names = list(matched)
fig, ax = plt.subplots(figsize=(7.6, 5))
y = np.arange(len(names))[::-1]
for yi, n in zip(y, names):
    r = 100 * (matched[n]["rate"]["inf_gain"] - 1); l = 100 * (matched[n]["landscape"]["inf_gain"] - 1)
    ax.plot([r, l], [yi, yi], color="#c9c8c2", lw=2, zorder=1)
    ax.scatter([r], [yi], s=60, color=COL["rate"], edgecolor="white", lw=1.2, zorder=3)
    ax.scatter([l], [yi], s=60, color=COL["landscape"], edgecolor="white", lw=1.2, zorder=3)
    ax.text(max(r, l) + 0.6, yi, f"resistance {matched[n]['rate']['res_gain']:.1f}×", va="center", fontsize=8, color="#52514e")
ax.set_yticks(y); ax.set_yticklabels(names); ax.set_xlim(0, 27)
ax.set_xlabel("influence gain (% faster host conversion vs memory reset)")
ax.scatter([], [], color=COL["rate"], label=NAME["rate"]); ax.scatter([], [], color=COL["landscape"], label=NAME["landscape"])
ax.legend(frameon=False, loc="upper right"); ax.grid(axis="y", visible=False)
ax.set_title("Figure 3. At equal resistance, landscape memory usually converts more,\nbut not under every condition (β recalibrated per condition)",
             loc="left", fontsize=11, fontweight="bold")
fig.tight_layout(); fig.savefig("fig3_where_it_holds.png", dpi=200)
print("saved")
