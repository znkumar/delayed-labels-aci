"""Fig. 4 (re-axed pooled sweep): severity of shared-state ACI above rolling CP against
gamma / gamma_deg(D), one curve per stream x delay, coloured by delay, with failure onsets marked.

Data and onset definition come unchanged from code/make_short.py (results/short/*.json):
onset = first grid step at which ACI's severity exceeds rolling CP's by more than 5 pp.
Usage: python make_onset_figure.py <path to the study's code/ folder>
"""
import os
import sys

CODE = os.path.abspath(sys.argv[1])
sys.path.insert(0, CODE)
os.chdir(CODE)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import make_short as ms  # noqa: E402
from methods import critical_gain, degenerate_gain as gamma_deg  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})

meta, sweep, table, sel, boot = ms.load()
df = ms.per_stream(table)
lines, onset = ms.pooled_lines(sweep, df)
sweep = sweep.assign(group=sweep.dataset.map(ms.group))
roll = df[df.method == "rolling"].groupby(["group", "delay"]).severity.mean()

DCOL = {47: "#9ecae1", 50: "#9ecae1", 191: "#4292c6", 200: "#4292c6", 500: "#2171b5", 1000: "#08306b"}
fig, ax = plt.subplots(figsize=(3.3, 2.2))
ratios = []
for g, D, x_c, y in lines:
    x = x_c * critical_gain(D) / gamma_deg(D)                 # gamma / gamma_deg(D)
    excess = 100 * (y - roll[(g, D)])
    ax.plot(x, excess, color=DCOL[D], lw=0.8, marker="o", ms=1.6, alpha=0.85)
    o = onset[(g, D)]
    if not np.isnan(o):
        r = o * critical_gain(D) / gamma_deg(D)
        ratios.append(r)
        ax.plot(r, np.interp(np.log(r), np.log(x), excess), "o", ms=3.2, mfc="none", mec="#c23b22", mew=0.9)
ratios = np.array(ratios)
ax.axhline(5, color="#c23b22", lw=0.7, ls=":")
ax.axvline(1.0, color="#6250d6", lw=1.0, ls="-.")
ax.text(1.08, 80, r"$\gamma_{\rm deg}$", color="#6250d6", fontsize=8, va="top")
ax.text(ax.get_xlim()[0] if False else 0.012, 7, "onset threshold (+5 pp)", color="#c23b22", fontsize=6.5)
ax.set_xscale("log")
ax.set_xlabel(r"step size relative to the cap, $\gamma/\gamma_{\rm deg}(D)$")
ax.set_ylabel("severity above rolling CP (pp)")
for D, lab in [(50, r"$D\leq50$"), (200, r"$D\approx200$"), (500, r"$D=500$"), (1000, r"$D=1000$")]:
    ax.plot([], [], color=DCOL[D], lw=1.2, label=lab)
ax.plot([], [], "o", ms=3.2, mfc="none", mec="#c23b22", label="failure onset")
ax.legend(frameon=False, fontsize=6.5, loc="upper left", handlelength=1.4)
fig.tight_layout(pad=0.3)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "onset.pdf")
fig.savefig(out)
fig.savefig(out.replace(".pdf", ".png"), dpi=200)
print(f"{len(ratios)} onsets / {len(lines)} curves; gamma/gamma_deg at onset: "
      f"min {ratios.min():.2f}, median {np.median(ratios):.2f}, max {ratios.max():.2f}")
oc = np.array([v for v in onset.values() if not np.isnan(v)])
print(f"gamma/gamma_c at onset (paper: 0.10-0.36, median 0.18): {oc.min():.2f}-{oc.max():.2f}, median {np.median(oc):.2f}")
