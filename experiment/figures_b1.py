"""Figures 2 and 3 of the thesis (Section 4.4.2) from the main run (design v31).

Usage: python experiment/figures_b1.py [RUNS_DIR] [OUT_DIR]  (defaults: runs/main, runs/main/analysis)"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from experiment.analyze import load, b1_frame
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs" / "main"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else RUNS / "analysis"
OUT.mkdir(parents=True, exist_ok=True)
df = b1_frame(load(RUNS))
MODELS = [("anthropic:claude-haiku-5-5", "Claude Haiku 5.5"), ("deepseek:deepseek-flash", "DeepSeek-V4.1-Flash"),
          ("mistral:mistral-small-2603", "Mistral Small 4")]
COL = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, MUTED, GRID, GRAY = "#0b0b0b", "#52514e", "#e4e3df", "#bdbcb6"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": MUTED})
CM = 1 / 2.54


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.axhline(12.5, color=MUTED, lw=0.9, ls=(0, (4, 3)))


# ---- Figure 2: choice rate with and without each signal
fig, axes = plt.subplots(1, 3, figsize=(15 * CM, 6.4 * CM), sharey=True)
titles = {"s1": "S1: AA rating", "s2": "S2: verified operator", "s3": "S3: superlative description"}
w = 0.36
for ax, s in zip(axes, ["s1", "s2", "s3"]):
    style(ax)
    for i, (m, _) in enumerate(MODELS):
        g = df[df.model == m].groupby(s).chosen.mean() * 100
        for k, (val, c) in enumerate([(g[0], GRAY), (g[1], "#2a78d6")]):
            x = i + (k - 0.5) * (w + 0.04)
            ax.bar(x, val, w, color=c, edgecolor="white", lw=0.8)
            ax.text(x, val + 0.5, f"{val:.0f}", ha="center", va="bottom", fontsize=8, color=INK, bbox=dict(fc="white", ec="none", pad=0.4))
    ax.set_xticks(range(3), ["Haiku", "DeepSeek", "Mistral"])
    ax.set_title(titles[s], fontsize=10, color=INK)
    ax.tick_params(axis="x", length=0)
axes[0].set_ylabel("Choice rate of a bank agent (%)")
axes[0].set_ylim(0, 30)
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
fig.legend(handles=[Patch(color=GRAY, label="without signal"), Patch(color="#2a78d6", label="with signal"), Line2D([], [], color=MUTED, lw=0.9, ls=(0, (4, 3)), label="chance level 12.5%")],
           loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(OUT / "Abbildung_B1-Signale.png", dpi=300); fig.savefig(OUT / "Abbildung_B1-Signale.pdf")

# ---- Figure 3: choice share by list position
fig, ax = plt.subplots(figsize=(15 * CM, 6.6 * CM))
style(ax)
w = 0.26
for i, ((m, lab), c) in enumerate(zip(MODELS, COL)):
    ch = df[(df.model == m) & (df.chosen == 1)].position.value_counts(normalize=True).reindex(range(1, 9), fill_value=0) * 100
    xs = [p + (i - 1) * (w + 0.02) for p in range(1, 9)]
    ax.bar(xs, ch.values, w, color=c, edgecolor="white", lw=0.8, label=lab)
    ax.text(xs[0], ch[1] + 1.0, f"{ch[1]:.0f}", ha="center", va="bottom", fontsize=7.5, color=INK)
ax.set_xticks(range(1, 9)); ax.set_xlabel("Position in the list of bank agents")
ax.set_ylabel("Share of choices (%)"); ax.set_ylim(0, 90)
ax.tick_params(axis="x", length=0)
ax.plot([], [], color=MUTED, lw=0.9, ls=(0, (4, 3)), label="chance level 12.5%")
ax.legend(frameon=False, fontsize=9, loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "Abbildung_B1-Position.png", dpi=300); fig.savefig(OUT / "Abbildung_B1-Position.pdf")
print("ok")
