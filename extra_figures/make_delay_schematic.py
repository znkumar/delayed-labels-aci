"""Schematic for Fig. 2: the label of step t arrives at step t+D+1 while predictions continue."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman"],
                     "mathtext.fontset": "stix", "font.size": 8.5, "pdf.fonttype": 42})

fig, ax = plt.subplots(figsize=(3.3, 1.05))
ax.set_xlim(-0.8, 11.6)
ax.set_ylim(-1.75, 1.55)
ax.axis("off")

ax.annotate("", xy=(11.2, 0), xytext=(-0.6, 0), arrowprops=dict(arrowstyle="->", lw=0.8))
ax.text(11.3, 0, "time", va="center", ha="left")
for x in range(11):
    ax.plot([x, x], [-0.13, 0.13], color="black", lw=0.6)
ax.scatter(range(1, 9), [0] * 8, s=16, color="#b3b3b3", zorder=3, linewidths=0)
ax.scatter([0, 9], [0, 0], s=22, color="black", zorder=4)

ax.text(0, -0.42, r"$t$", ha="center", va="top")
ax.text(4.5, -0.42, r"$t{+}1,\ \dots,\ t{+}D$", ha="center", va="top")
ax.text(9, -0.42, r"$t{+}D{+}1$", ha="center", va="top")
ax.text(4.5, -1.15, "predictions issued while the label is pending (grey)",
        ha="center", va="top", fontsize=7.5, color="#444444")

ax.add_patch(FancyArrowPatch((0, 0.25), (9, 0.25), connectionstyle="arc3,rad=-0.22",
                             arrowstyle="-|>", mutation_scale=7, lw=0.9, color="black"))
ax.text(4.5, 1.25, r"label $y_t$ in transit", ha="center", va="bottom")
ax.text(9.25, 0.55, r"update with $e_t$", ha="left", va="bottom", fontsize=7.5)

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "delay_schematic.pdf")
fig.savefig(out, bbox_inches="tight", pad_inches=0.01)
print("wrote", out)
