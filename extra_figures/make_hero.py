"""Fig. 1 (hero): what cumulative coverage reports vs. what a user of delayed ACI receives.

Bike, D = 200, ACI tuned without delay (and DA-ACI for comparison).
Data in hero_data.npz were recovered from the vector paths of the original hero.pdf
(curves and infinite-interval bands; checks: bands cover 49.8% of steps, cumulative
coverage ends at 0.905, DA-ACI worst 500-step window 0.64).

Panels share the step axis:
  (a) cumulative coverage   - the number that gets reported, flat at 0.9
  (b) 500-step usable coverage - what the user actually gets, repeatedly hits 0
  (c) the interval issued at each step - finite, or infinite (the blow-up)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman"],
                     "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})

d = np.load(os.path.join(HERE, "hero_data.npz"))
cum, win, da_win, bands = d["aci_cum"], d["aci_win"], d["da_win"], d["bands"]
XMAX = float(cum[-1, 0])
TARGET = 0.9
BLUE, RED, GREEN, GREY = "#2a78d6", "#d62a2a", "#1baf7a", "#8a8a8a"
inf_frac = (bands[:, 1] - bands[:, 0]).sum() / XMAX

fig, (ax_a, ax_b, ax_c) = plt.subplots(
    3, 1, figsize=(3.33, 3.6), sharex=True,
    gridspec_kw={"height_ratios": [1.0, 2.1, 0.75], "hspace": 0.62})

def title(ax, letter, text):
    """Bold panel letter in the left margin, title text aligned with the plot area."""
    ax.text(-0.13, 1.06, letter, transform=ax.transAxes, fontweight="bold", fontsize=9,
            va="bottom", ha="left")
    ax.text(0.0, 1.06, text, transform=ax.transAxes, fontsize=8, va="bottom", ha="left")


# (a) cumulative coverage: calm, on target
ax_a.axhline(TARGET, color="black", lw=0.6, ls=":")
ax_a.plot(cum[:, 0], cum[:, 1], color=BLUE, lw=1.8)
ax_a.set_ylim(0, 1.05)
ax_a.set_yticks([0, 0.9])
title(ax_a, "a", "Cumulative coverage: what gets reported")
ax_a.text(XMAX, cum[-1, 1] - 0.12, f"ends at {cum[-1, 1]:.3f}", ha="right", va="top",
          fontsize=8, color=BLUE)

# (b) usable coverage per 500-step window: crashes to zero
ax_b.axhline(TARGET, color="black", lw=0.6, ls=":")
ax_b.fill_between(win[:, 0], win[:, 1], TARGET, where=win[:, 1] < TARGET, color=RED,
                  alpha=0.18, lw=0, interpolate=True)
ax_b.plot(da_win[:, 0], da_win[:, 1], color=GREEN, lw=0.9)
ax_b.plot(win[:, 0], win[:, 1], color=BLUE, lw=1.4)
ax_b.set_ylim(0, 1.17)
ax_b.set_yticks([0, 0.5, 0.9])
title(ax_b, "b", "Coverage in each 500-step window: what the user gets")
# mark the stretches where window coverage is exactly zero on the axis itself
zero = win[:, 1] < 0.005
starts = np.flatnonzero(zero & ~np.r_[False, zero[:-1]])
ends = np.flatnonzero(zero & ~np.r_[zero[1:], False])
for s, e in zip(starts, ends):
    ax_b.plot([win[s, 0], win[e, 0]], [0, 0], color=RED, lw=4, solid_capstyle="butt",
              clip_on=False, zorder=5)
ax_b.get_yticklabels()[0].set_color(RED)
ax_b.text(XMAX, 1.0, "DA-ACI ($\\gamma_{\\rm deg}$ cap)", ha="right", va="bottom",
          fontsize=7, color=GREEN)
ax_b.text(win[0, 0], 1.0, "ACI (no-delay tuning)", ha="left", va="bottom", fontsize=7,
          color=BLUE)

# (c) the interval issued at each step: finite or infinite
for lo, hi in bands:
    ax_c.axvspan(lo, hi, ymin=0, ymax=1, color=RED, lw=0)
widest = bands[np.argsort(bands[:, 1] - bands[:, 0])[-4:]]
for lo, hi in widest:
    ax_c.text((lo + hi) / 2, 0.5, r"$\infty$", ha="center", va="center", color="white",
              fontsize=11, fontweight="bold")
ax_c.set_ylim(0, 1)
ax_c.set_yticks([])
ax_c.spines["left"].set_visible(False)
title(ax_c, "c", r"Interval issued: infinite ($\infty$) at half of all steps")

ax_c.set_xlim(0, XMAX)
ax_c.set_xlabel("evaluation step (Bike, $D=200$, ACI tuned without delay)")
for ax in (ax_a, ax_b):
    ax.tick_params(labelsize=7)
ax_c.tick_params(labelsize=7)

out = os.path.join(HERE, "hero.pdf")
fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
fig.savefig(out.replace(".pdf", "_preview.png"), dpi=300, bbox_inches="tight", pad_inches=0.04,
            facecolor="white")
print("wrote", out)
