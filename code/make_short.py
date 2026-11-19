"""Tables, figures and number macros for the short paper, from results/short/*.json.

Every number in short/main.tex is either in a generated table or a macro
\\R{metric}{method}{group}{delay} defined in short/tables/numbers*.tex.
"""
import json
import math
import os

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from methods import critical_gain, degenerate_gain as gamma_deg

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results", "short")
PAPER = os.path.join(HERE, "..", "out")
FIG, TAB = os.path.join(PAPER, "figures"), os.path.join(PAPER, "tables")

METHODS = [("rolling", "Roll"), ("aci0", r"ACI$_0$"), ("aci", r"ACI$_D$"), ("iaci", "Int"),
           ("smith", "Smith"), ("daci", "DA"), ("dacic", r"DA-$c$"), ("oracle", r"Orc$^\ast$")]
LONGNAME = {"rolling": "Rolling CP", "aci0": "ACI (tuned at $D{=}0$)", "aci": "ACI (tuned at true $D$)",
            "iaci": "Interleaved ACI", "smith": "Smith ACI", "smith_u": "Smith ACI (unclipped)",
            "daci": r"DA-ACI ($\gamma_{\rm deg}$ cap)", "dacic": r"DA-ACI ($c\gamma_c$ cap)", "oracle": "Oracle ACI"}
NAME = dict(METHODS + [("smith_u", "Smith-u")])
MAIN = [m for m, _ in METHODS]
DEPLOYABLE = ["rolling", "aci0", "aci", "iaci", "smith", "daci", "dacic"]
COMPARE = [m for m in DEPLOYABLE if m != "daci"]
TABLE_DEP = [m for m in DEPLOYABLE if m != "dacic"]  # deployable methods shown in Table 1
COLOR = {"aci": "#2a78d6", "iaci": "#eb6834", "daci": "#1baf7a", "oracle": "#eda100", "smith": "#e87ba4"}
INK, GRID_C, REF = "#0b0b0b", "#e1e0d9", "#898781"
REAL = ["Elec2", "Bike", "Housing"]
DEMAND = [("Demand-h48", 47), ("Demand-h192", 191)]
LABEL = {"Elec2": "Elec2", "Bike": "Bike", "Housing": "Housing", "Synthetic": r"Synthetic$^\dagger$",
         "Demand-h48": r"Demand $h{=}48$", "Demand-h192": r"Demand $h{=}192$",
         "SynthLong": r"Synth-long$^\dagger$", "Original": r"Original$^\dagger$"}
SEEDED = ("Synthetic-", "SynthLong-", "Original-")
FRAC = {0.03125: "1/32", 0.0625: "1/16", 0.125: "1/8", 0.25: "1/4", 0.5: "1/2", 1.0: "1"}

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK,
    "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.3, "axes.grid": True, "grid.color": GRID_C,
    "grid.linewidth": 0.5, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
})


def group(name):
    return name.rsplit("-", 1)[0] if name.startswith(SEEDED) else name


def load():
    meta = json.load(open(os.path.join(RES, "meta.json")))
    sweep = pd.DataFrame(json.load(open(os.path.join(RES, "sweep.json"))))
    table = pd.DataFrame(json.load(open(os.path.join(RES, "table.json"))))
    sel = json.load(open(os.path.join(RES, "select.json")))
    boot = pd.DataFrame(json.load(open(os.path.join(RES, "bootstrap.json"))))
    # basic (reverse-percentile) intervals from the stored 2.5/97.5 bootstrap percentiles:
    # [2 S - q97.5, 2 S - q2.5], clipped to the attainable range
    boot = boot.rename(columns={"lo": "plo", "hi": "phi", "diff_lo": "pdiff_lo", "diff_hi": "pdiff_hi"})
    top = 1 - meta["alpha"]
    boot["lo"] = (2 * boot.severity - boot.phi).clip(0, top)
    boot["hi"] = (2 * boot.severity - boot.plo).clip(0, top)
    boot["diff_lo"] = (2 * boot["diff"] - boot.pdiff_hi).clip(-top, top)
    boot["diff_hi"] = (2 * boot["diff"] - boot.pdiff_lo).clip(-top, top)
    return meta, sweep, table, sel, boot


def per_stream(table):
    """One row per (stream, delay, method): rolling CP and the tuned/oracle picks of run_short.tune."""
    df = table.copy()
    base = df[(df.method == "rolling") & (df.delay == 0)].set_index("dataset").width
    df["wratio"] = df.width / df.dataset.map(base)
    df["group"] = df.dataset.map(group)
    return df


COLS = {"S": "severity", "UW": "uw", "worst": "worst", "W": "wratio", "deg": "degenerate",
        "cov": "coverage", "inf": "inf", "empty": "empty", "step": "step"}
FMT = {"S": lambda x: f"{100 * x:.1f}", "UW": lambda x: f"{100 * x:.0f}", "worst": lambda x: f"{x:.2f}",
       "W": lambda x: f"{x:.2f}", "deg": lambda x: f"{100 * x:.1f}", "cov": lambda x: f"{x:.3f}",
       "inf": lambda x: f"{100 * x:.1f}", "empty": lambda x: f"{100 * x:.1f}", "step": lambda x: f"{x:.2g}"}
BETTER = {"S": min, "UW": min, "worst": max}


def ci(x):
    x = np.asarray(x, float)
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else 0.0


def aggregate(df):
    g = df.groupby(["group", "delay", "method"])
    cols = list(COLS.values())
    return g[cols].mean(), g[cols].agg(ci)


def rows_for(mean, metrics, keys, methods, bold_among=DEPLOYABLE, metric_major=False):
    out = []
    prev = None
    for grp, D in keys:
        cells = [LABEL[grp] if grp != prev else "", str(D)]
        prev = grp
        text = {(m, k): FMT[k](mean.loc[(grp, D, m), COLS[k]]) for m in methods for k in metrics}
        best = {k: BETTER[k](float(text[(m, k)]) for m in bold_among if m in methods)
                for k in metrics if k in BETTER and bold_among}
        order = [(m, k) for k in metrics for m in methods] if metric_major else \
            [(m, k) for m in methods for k in metrics]
        for m, k in order:
            s = text[(m, k)]
            bold = k in best and m in bold_among and float(s) == best[k]
            cells.append(r"\textbf{" + s + "}" if bold else s)
        out.append(" & ".join(cells) + r" \\")
    return "\n".join(out) + "\n"


def main_keys():
    keys = [(g, D) for g in REAL + ["Synthetic"] for D in [50, 200]] + DEMAND
    return keys + [("SynthLong", 1000)]


TABLE1 = [k for k in main_keys() if k[0] != "SynthLong"]  # the ten D <= 200 settings
# rows of the printed Table 1: the ten D <= 200 settings plus D = 1000 on the injected-delay streams
PRINTED = [(g, D) for g in REAL for D in [50, 200, 1000]] + [("Synthetic", 50), ("Synthetic", 200),
                                                             ("SynthLong", 1000)] + DEMAND
ALL_KEYS = [(g, D) for g in REAL + ["Synthetic"] for D in [0, 50, 200, 500, 1000]]


def write(name, text):
    with open(os.path.join(TAB, name), "w", encoding="utf-8") as f:
        f.write(text)


def pp(x):
    return f"{100 * x:.1f}".replace("-", "$-$")


# ------------------------------------------------------------------ figures

def fig_sweep(sweep, meta, groups, fname, delays):
    """UW and worst-window coverage vs gamma, one column per delay, for the given stream groups."""
    sweep = sweep.assign(group=sweep.dataset.map(group))
    for grp in groups:
        sub = sweep[sweep.group == grp].groupby(["delay", "method", "step"])[["uw", "worst"]].mean().reset_index()
        g0 = [v for k, v in meta["gamma0"].items() if group(k) == grp]
        fig, axes = plt.subplots(2, len(delays), figsize=(7.0, 2.9), sharex=True, sharey="row", squeeze=False)
        for j, D in enumerate(delays):
            for i, (metric, ylab) in enumerate([("uw", "undercovered\nwindows"), ("worst", "worst-window\ncoverage")]):
                ax = axes[i, j]
                for m in ["aci", "iaci", "smith"]:
                    s = sub[(sub.delay == D) & (sub.method == m)].sort_values("step")
                    if len(s):
                        ax.plot(s.step, s[metric], color=COLOR[m], marker="o", ms=2.2, lw=1.1,
                                label={"aci": "ACI", "iaci": "Interleaved ACI", "smith": "Smith ACI"}[m])
                if D > 0:
                    ax.axvline(critical_gain(D), color=INK, lw=0.8, label=r"$\gamma_c(D)$")
                    ax.axvline(critical_gain(D) / 2, color=INK, lw=0.8, ls="--", label=r"$\gamma_c(D)/2$")
                    ax.axvline(gamma_deg(D), color="#6250d6", lw=0.9, ls="-.", label=r"$\gamma_{\mathrm{deg}}(D)$")
                ax.axvline(np.median(g0), color=REF, lw=0.8, ls=":", label=r"$\gamma_0$ (tuned at $D{=}0$)")
                ax.set_xscale("log")
                if i == 0:
                    ax.set_title(f"$D={D}$", color=INK)
                    ax.set_ylim(-0.02, 1.0)
                else:
                    ax.set_ylim(-0.02, 0.92)
                    ax.set_xlabel(r"step size $\gamma$")
                if j == 0:
                    ax.set_ylabel(ylab)
        h, l = axes[0, -1].get_legend_handles_labels()
        uniq = dict(zip(l, h))
        fig.legend(uniq.values(), uniq.keys(), loc="upper center", ncol=7, frameon=False,
                   bbox_to_anchor=(0.5, 1.0), handlelength=1.6)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        fig.savefig(os.path.join(FIG, fname.format(grp=grp)))
        plt.close(fig)


def fig_sweep_pairs(sweep, meta, groups, fname):
    """One full-width figure: for each stream group, a D=0 column and a column at its evaluated delay."""
    sweep = sweep.assign(group=sweep.dataset.map(group))
    cols = []
    for grp in groups:
        Ds = meta["delays"][next(k for k in meta["delays"] if group(k) == grp)]
        cols += [(grp, D) for D in Ds]
    fig, axes = plt.subplots(2, len(cols), figsize=(7.0, 2.9), sharex=True, sharey="row")
    title = {"Demand-h48": "Demand h=48", "Demand-h192": "Demand h=192", "SynthLong": "Synth-long"}
    for j, (grp, D) in enumerate(cols):
        sub = sweep[(sweep.group == grp) & (sweep.delay == D)].groupby(["method", "step"])[["uw", "worst"]].mean().reset_index()
        g0 = [v for k, v in meta["gamma0"].items() if group(k) == grp]
        for i, metric in enumerate(["uw", "worst"]):
            ax = axes[i, j]
            for m in ["aci", "iaci", "smith"]:
                s = sub[sub.method == m].sort_values("step")
                if len(s):
                    ax.plot(s.step, s[metric], color=COLOR[m], marker="o", ms=2, lw=1.0,
                            label={"aci": "ACI", "iaci": "Interleaved ACI", "smith": "Smith ACI"}[m])
            if D > 0:
                ax.axvline(critical_gain(D), color=INK, lw=0.8, label=r"$\gamma_c(D)$")
                ax.axvline(critical_gain(D) / 2, color=INK, lw=0.8, ls="--", label=r"$\gamma_c(D)/2$")
                ax.axvline(gamma_deg(D), color="#6250d6", lw=0.9, ls="-.", label=r"$\gamma_{\mathrm{deg}}(D)$")
            ax.axvline(np.median(g0), color=REF, lw=0.8, ls=":", label=r"$\gamma_0$")
            ax.set_xscale("log")
            ax.set_xticks([1e-4, 1e-2])
            if i == 0:
                ax.set_title(f"{title[grp]}\n$D={D}$", color=INK)
                ax.set_ylim(-0.02, 1.0)
            else:
                ax.set_ylim(-0.02, 0.92)
                ax.set_xlabel(r"$\gamma$")
        axes[0, 0].set_ylabel("undercovered\nwindows")
        axes[1, 0].set_ylabel("worst-window\ncoverage")
    h, l = axes[0, 1].get_legend_handles_labels()
    uniq = dict(zip(l, h))
    fig.legend(uniq.values(), uniq.keys(), loc="upper center", ncol=7, frameon=False,
               bbox_to_anchor=(0.5, 1.0), handlelength=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(FIG, fname))
    plt.close(fig)


POOLED = [(g, D) for g in REAL + ["Synthetic"] for D in [50, 200, 500, 1000]] + DEMAND + [("SynthLong", 1000)]


def pooled_lines(sweep, df):
    """Shared-ACI severity against gamma / gamma_c(D), one curve per stream group x delay, and the
    first grid ratio at which severity exceeds rolling CP's by more than 5 pp (failure onset)."""
    sweep = sweep.assign(group=sweep.dataset.map(group))
    roll = df[df.method == "rolling"].groupby(["group", "delay"]).severity.mean()
    lines, onset = [], {}
    for g, D in POOLED:
        s = sweep[(sweep.group == g) & (sweep.delay == D) & (sweep.method == "aci")]
        s = s.groupby("step").severity.mean().sort_index()
        x = s.index.values / critical_gain(D)
        lines.append((g, D, x, s.values))
        bad = x[s.values > roll[(g, D)] + 0.05]
        onset[(g, D)] = bad.min() if len(bad) else np.nan
    return lines, onset


def fig_pooled(lines, fname):
    fig, ax = plt.subplots(figsize=(3.3, 2.15))
    for g, D, x, y in lines:
        ax.plot(x, 100 * y, color="#9fb7d6", lw=0.7, alpha=0.9)
    # median of the curves on a common grid; each curve is held flat beyond its own range
    xs = np.logspace(-2, 1, 200)
    ys = np.array([np.interp(np.log(xs), np.log(x), y) for _, _, x, y in lines])
    ax.plot(xs, 100 * np.median(ys, axis=0), color=COLOR["aci"], lw=2.2, label="median")
    r = gamma_deg(1000) / critical_gain(1000)
    ax.axvline(r, color="#6250d6", lw=1.0, ls="-.")
    ax.axvline(1.0, color=INK, lw=1.0)
    ax.text(r * 0.85, 84, r"$\gamma_{\rm deg}/\gamma_c$", ha="right", va="top", fontsize=7, color="#6250d6")
    ax.text(0.85, 84, "linear\nstability", ha="right", va="top", fontsize=7, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel(r"step size relative to linear stability, $\gamma/\gamma_c(D)$")
    ax.set_ylabel("severity S (pp)")
    ax.set_ylim(0, 92)
    ax.legend(loc="lower right", frameon=False, fontsize=7)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(FIG, fname))
    plt.close(fig)


def main_table(mean, half, boot, keys, fname="main_S.tex"):
    """Table 1: severity with 95% CIs (block bootstrap on real/Demand streams, t over seeds on synthetic)."""
    methods = ["rolling", "aci0", "aci", "iaci", "smith", "daci", "oracle"]
    b = boot.set_index(["dataset", "delay", "method"])
    out, prev = [], None
    for g, D in keys:
        vals = {m: FMT["S"](mean.loc[(g, D, m), "severity"]) for m in methods}
        best = min(float(vals[m]) for m in methods if m != "oracle")
        top = [LABEL[g] if g != prev else "", str(D)]
        bot = ["", ""]
        prev = g
        for m in methods:
            top.append(r"\textbf{" + vals[m] + "}" if m != "oracle" and float(vals[m]) == best else vals[m])
            if (g, D, m) in b.index:
                lo, hi = b.loc[(g, D, m), "lo"], b.loc[(g, D, m), "hi"]
            else:
                mu, h = mean.loc[(g, D, m), "severity"], half.loc[(g, D, m), "severity"]
                lo, hi = mu - h, mu + h
            s = mean.loc[(g, D, m), "severity"]
            mark = r"$^\ddagger$" if not lo - 1e-12 <= s <= hi + 1e-12 else ""  # estimate outside its interval
            bot.append(r"{\scriptsize[" + FMT["S"](lo) + ", " + FMT["S"](hi) + "]" + mark + "}")
        out.append(" & ".join(top) + r" \\")
        out.append(" & ".join(bot) + r" \\ \addlinespace[2pt]")
    write(fname, "\n".join(out) + "\n")


def main_marked(mean, boot, psyn, keys, fname="main_S.tex"):
    """Table 1: severity point estimates, each competitor marked where the paired 95% CI for
    DA-ACI minus it excludes zero (block bootstrap on real/Demand streams, paired t on seeded ones)."""
    methods = ["rolling", "aci0", "aci", "iaci", "smith", "daci", "oracle"]
    b = boot.set_index(["dataset", "delay", "method"])
    ps = psyn.set_index(["group", "delay", "method"])
    out, prev = [], None
    for g, D in keys:
        vals = {m: FMT["S"](mean.loc[(g, D, m), "severity"]) for m in methods}
        best = min(float(vals[m]) for m in methods if m != "oracle")
        cells = [LABEL[g] if g != prev else "", str(D)]
        prev = g
        for m in methods:
            s = r"\textbf{" + vals[m] + "}" if m != "oracle" and float(vals[m]) == best else vals[m]
            if m != "daci":
                r = b.loc[(g, D, m)] if (g, D, m) in b.index else ps.loc[(g, D, m)]
                if r.diff_hi < 0:
                    s += r"$^{\blacktriangle}$"
                elif r.diff_lo > 0:
                    s += r"$^{\triangledown}$"
            cells.append(s)
        out.append(" & ".join(cells) + r" \\")
    write(fname, "\n".join(out) + "\n")


def fig_hero(meta, table, fname, ds="Bike", D=200):
    """Windowed vs cumulative coverage over time for ACI tuned at D = 0 and DA-ACI on one stream."""
    import streams
    from methods import local_coverage, run
    s = streams.REAL[ds]()
    n = len(s.scores)
    p = int(meta["prefix"] * n)
    fig, ax = plt.subplots(figsize=(3.3, 2.75))
    out = {}
    for m, label in [("aci0", "ACI (tuned at $D{=}0$)"), ("daci", r"DA-ACI ($\gamma_{\rm deg}$ cap)")]:
        step = table[(table.dataset == ds) & (table.delay == D) & (table.method == m)].step.iloc[0]
        q, err = run(s.cal_scores, s.scores, "aci", D, meta["alpha"], step)
        e, full = err[p:], np.isposinf(q[p:])
        lc = local_coverage(np.maximum(e, full), meta["window"])
        cum = np.cumsum(1 - e) / np.arange(1, len(e) + 1)
        x = np.arange(meta["window"], len(e) + 1)
        col = COLOR["aci"] if m == "aci0" else COLOR["daci"]
        ax.plot(x, lc, color=col, lw=1.0, label=f"{label}, 500-step window")
        ax.plot(np.arange(1, len(e) + 1), cum, color=col, lw=1.4, ls="--", label=f"{label}, cumulative")
        out[m] = (full, cum[-1])
    full = out["aci0"][0]
    ax.fill_between(np.arange(1, len(full) + 1), 0, 1.02, where=full, color="#f2b8b5", alpha=0.6, lw=0,
                    step="mid", label="ACI issues an infinite interval")
    ax.axhline(1 - meta["alpha"], color=INK, lw=0.6)
    ax.set_ylim(0, 1.02)
    ax.set_xlim(0, len(full))
    ax.set_xlabel(f"evaluation step ({ds}, $D={D}$)")
    ax.set_ylabel("coverage")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=1, fontsize=6.5, frameon=False,
               handlelength=2.2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.71))
    fig.savefig(os.path.join(FIG, fname))
    plt.close(fig)
    return {m: v[1] for m, v in out.items()}, float(full.mean())


def headline(mean, df, onset, M):
    """Numbers quoted in the abstract, Fig. 1 and Table 1 captions."""
    on = np.array([v for v in onset.values() if not np.isnan(v)])
    M.put("onset", "min", "x", 0, f"{on.min():.2f}")
    M.put("onset", "max", "x", 0, f"{on.max():.2f}")
    M.put("onset", "med", "x", 0, f"{np.median(on):.2f}")
    M.put("onset", "n", "x", 0, str(len(on)))
    M.put("nlines", "x", "x", 0, str(len(onset)))
    M.put("onsetdeg", "min", "x", 0, f"{on.min() / (gamma_deg(1000) / critical_gain(1000)):.1f}")
    # DA-ACI width relative to rolling CP over the Table-1 settings; degenerate share at any D > 0
    for tag, keys in [("t1", TABLE1), ("printed", PRINTED)]:
        w = [mean.loc[(g, D, "daci"), "wratio"] / mean.loc[(g, D, "rolling"), "wratio"] - 1 for g, D in keys]
        M.put("wdiff", "daci", tag, 0, f"{100 * max(w):.0f}")
    # at D >= 500, the most any deployable method improves on rolling CP
    gains = []
    for (g, D), s in mean.reset_index().groupby(["group", "delay"]):
        if D >= 500 and g in REAL + ["Synthetic", "SynthLong"]:
            dep = s[s.method.isin(TABLE_DEP)].severity.min()
            gains.append(s[s.method == "rolling"].severity.iloc[0] - dep)
    M.put("gain500", "max", "x", 0, f"{100 * max(gains):.1f}")
    # clipped vs unclipped Smith ACI
    sm = mean.reset_index().pivot_table(index=["group", "delay"], columns="method", values="severity")
    sm = sm[["smith", "smith_u"]].dropna()
    M.put("smithdiff", "max", "x", 0, f"{100 * (sm.smith - sm.smith_u).abs().max():.1f}")
    M.put("smithdiff", "med", "x", 0, f"{100 * (sm.smith - sm.smith_u).abs().median():.1f}")
    # ACI tuned at D = 0 vs rolling CP at D ~ 50
    inj = [(g, 50) for g in REAL + ["Synthetic"]]
    M.put("aci0ratio", "min", "x", 50, f"{min(S(mean, 'aci0', g, D) / S(mean, 'rolling', g, D) for g, D in inj):.1f}")
    M.put("aci0ratio", "max", "x", 50, f"{max(S(mean, 'aci0', g, D) / S(mean, 'rolling', g, D) for g, D in inj):.1f}")


# ------------------------------------------------------------------ macros

class Macros:
    def __init__(self):
        self.out = [r"\makeatletter"]

    def put(self, a, b, c, d, v):
        self.out.append(rf"\@namedef{{r@{a}@{b}@{c}@{d}}}{{{v}}}")

    def save(self, name, header=()):
        write(name, "\n".join(list(header) + self.out + [r"\makeatother"]) + "\n")


def num(n):
    return f"{n:,}".replace(",", "{,}")


def macros(mean, half, df, meta, sel, sweep, table):
    M = Macros()
    for (grp, D, m), r in mean.iterrows():
        for k, col in COLS.items():
            M.put(k, m, grp, D, FMT[k](r[col]))
            M.put(k + "ci", m, grp, D, FMT[k](half.loc[(grp, D, m), col]))
    for k, v in meta["gamma0"].items():
        if not k.startswith(SEEDED):
            M.put("gamma0", "x", k, 0, f"{v:.2g}")
    M.put("cstar", "x", "x", 0, f"{meta['c_star']:g}")
    M.put("cstarfrac", "x", "x", 0, FRAC[meta["c_star"]])
    for D in [10, 47, 50, 191, 200, 500, 1000]:
        M.put("gc", "x", "x", D, f"{critical_gain(D):.4f}")
        M.put("cap", "x", "x", D, f"{meta['c_star'] * critical_gain(D):.4f}")
        M.put("relay", "x", "x", D, num(round(D / (0.1 * 0.9))))
    # Prop. 1 bound for shared ACI at gamma_0, per stream and delay
    for ds, info in meta["streams"].items():
        if ds.startswith(SEEDED) or ds not in meta["gamma0"]:
            continue
        T, g = info["n_eval"], meta["gamma0"][ds]
        for D in meta["delays"][ds]:
            M.put("bound", "aci", ds, D, f"{(0.9 + (D + 1) * g) / (g * T) + D * 0.9 / T:.3f}")
            M.put("cycles", "x", ds, D, f"{T / (D / 0.09):.1f}" if D else "--")
        M.put("neval", "x", ds, 0, num(T))
    for grp in ["Synthetic", "SynthLong"]:
        T = next(v["n_eval"] for k, v in meta["streams"].items() if group(k) == grp)
        M.put("neval", "x", grp, 0, num(T))
        for D in [1000]:
            M.put("cycles", "x", grp, D, f"{T / (D / 0.09):.1f}")
    # measured limit-cycle periods of ACI at gamma_0 (only clear oscillations, ACF peak >= 0.2)
    a = df[(df.method == "aci0") & (df.acf >= 0.2) & (df.delay >= 500)]
    ratios = {}
    for (grp, D), s in a.groupby(["group", "delay"]):
        if grp == "Original":
            continue
        ratios[(grp, D)] = s.period.median() / D
    lo, hi = min(ratios, key=ratios.get), max(ratios, key=ratios.get)
    M.put("periodratio", "min", "x", 0, f"{ratios[lo]:.1f}")
    M.put("periodratio", "max", "x", 0, f"{ratios[hi]:.1f}")
    M.put("periodwhere", "min", "x", 0, f"{lo[0]}, $D{{=}}{lo[1]}$")
    M.put("periodwhere", "max", "x", 0, f"{hi[0]}, $D{{=}}{hi[1]}$")
    nruns = len(sweep) + len(table[table.method == "rolling"]) + len(sel["rows"])
    M.put("nruns", "x", "x", 0, num(nruns))
    M.put("bootB", "x", "x", 0, num(meta["boot_B"]))
    M.save("numbers.tex", [r"\makeatletter",
                           r"\newcommand{\R}[4]{\@ifundefined{r@#1@#2@#3@#4}{\textbf{??}}{\csname r@#1@#2@#3@#4\endcsname}}",
                           r"\makeatother"])


def S(mean, m, g, D):  # severity as printed in the tables
    return float(FMT["S"](mean.loc[(g, D, m), "severity"]))


def paired_synthetic(df):
    """Per-seed paired differences DA-ACI minus each other method on seeded groups (t interval)."""
    rows = []
    for (g, D), s in df[df.dataset.str.startswith(SEEDED)].groupby(["group", "delay"]):
        p = s.pivot_table(index="dataset", columns="method", values="severity")
        for m in COMPARE + ["oracle"]:
            d = p["daci"] - p[m]
            rows.append({"group": g, "delay": D, "method": m, "diff": d.mean(),
                         "diff_lo": d.mean() - ci(d), "diff_hi": d.mean() + ci(d)})
    return pd.DataFrame(rows)


def verdict(lo, hi):
    return "better" if hi < 0 else "worse" if lo > 0 else "tie"


def extras(mean, half, df, meta, sel, boot, psyn, onset):
    M = Macros()
    headline(mean, df, onset, M)
    # gap of each DA variant to the oracle over the ten D <= 200 settings of Table 1
    for v in ["daci", "dacic"]:
        gaps = [S(mean, v, g, D) - S(mean, "oracle", g, D) for g, D in TABLE1]
        M.put("gapmax", v, "all", 200, f"{max(gaps):.1f}")
        M.put("gapmed", v, "all", 200, f"{np.median(gaps):.1f}")
        best = [(g, D) for g, D in TABLE1 if S(mean, v, g, D) == min(S(mean, m, g, D) for m in TABLE_DEP)]
        M.put("nbest", v, "all", 200, str(len(best)))
    # best deployable severity per stream group and delay
    for (g, D), s in mean.reset_index().groupby(["group", "delay"]):
        dep = s[s.method.isin(TABLE_DEP)]
        best = dep.loc[dep.severity.idxmin()]
        M.put("bestdep", "S", g, D, FMT["S"](best.severity))
        M.put("bestdep", "m", g, D, LONGNAME[best.method])
    # largest share of degenerate sets at any D > 0, per method (percent, two decimals)
    main_groups = ~df.group.isin(["Original"])
    for m in ["daci", "dacic", "iaci", "smith", "smith_u", "aci", "aci0"]:
        mx = df[(df.method == m) & (df.delay > 0) & main_groups].groupby(["group", "delay"]).degenerate.mean().max()
        M.put("maxdeg", m, "all", 0, f"{100 * mx:.1f}")
    for D in [47, 50, 191, 200, 500, 1000]:
        M.put("gdeg", "x", "x", D, f"{gamma_deg(D):.2g}")
        M.put("gdegratio", "x", "x", D, f"{gamma_deg(D) / critical_gain(D):.3f}")
    o = df[(df.method == "oracle") & (df.delay > 0) & main_groups]
    r = o.step / o.delay.map(critical_gain)
    M.put("oracleratio", "min", "x", 0, f"{r.quantile(0.1):.2f}")
    M.put("oracleratio", "max", "x", 0, f"{r.quantile(0.9):.2f}")
    M.put("oracleratio", "med", "x", 0, f"{r.median():.2f}")
    rd = o.step / o.delay.map(gamma_deg)
    M.put("oracledeg", "med", "x", 0, f"{rd.median():.2f}")
    M.put("oracledeg", "min", "x", 0, f"{rd.quantile(0.1):.2f}")
    M.put("oracledeg", "max", "x", 0, f"{rd.quantile(0.9):.2f}")
    # how often each DA cap binds (effective step == cap) at D > 0
    for v, capf in [("daci", gamma_deg), ("dacic", lambda D: meta["c_star"] * critical_gain(D))]:
        s = df[(df.method == v) & (df.delay > 0) & main_groups]
        bind = np.isclose(s.step, s.delay.map(capf))
        M.put("capbind", v, "all", 0, f"{100 * bind.mean():.0f}")
    # cap-factor selection (ablation)
    lines = []
    for c, val in sorted(sel["severity_by_c"].items(), key=lambda kv: float(kv[0])):
        frac = FRAC[float(c)]
        M.put("csel", "x", "x", frac.replace("/", "o"), f"{100 * val:.1f}")
        lines.append(f"${frac}$ & {100 * val:.1f}" + (r"$^\star$" if float(c) == meta["c_star"] else "") + r" \\")
    write("app_csel.tex", "\n".join(lines) + "\n")

    # ---- bootstrap: severity CIs and paired DA-ACI differences on real / Demand streams
    b = boot.set_index(["dataset", "delay", "method"])
    for (ds, D, m), r in b.iterrows():
        M.put("blo", m, ds, D, FMT["S"](r.lo))
        M.put("bhi", m, ds, D, FMT["S"](r.hi))
        if m != "daci":
            M.put("dlo", m, ds, D, pp(r.diff_lo))
            M.put("dhi", m, ds, D, pp(r.diff_hi))
            M.put("dd", m, ds, D, pp(r["diff"]))
    main_table(mean, half, boot, [(g, D) for g in REAL + ["Synthetic"] for D in [0, 500, 1000]] +
               [("SynthLong", 1000)], "app_boot.tex")
    # paired differences: real/Demand (block bootstrap) and seeded groups (paired t over seeds)
    ps = psyn.set_index(["group", "delay", "method"])
    pkeys = [(g, D, "boot") for g in REAL for D in [50, 200, 500, 1000]] + [(g, D, "boot") for g, D in DEMAND] + \
            [("Synthetic", D, "seed") for D in [50, 200, 500, 1000]] + [("SynthLong", 1000, "seed")]
    lines, prev = [], None
    tally = {m: {"better": 0, "worse": 0, "tie": 0} for m in COMPARE + ["oracle"]}
    tally_mod = {m: {"better": 0, "worse": 0, "tie": 0} for m in COMPARE + ["oracle"]}
    for g, D, kind in pkeys:
        cells = [LABEL[g] if g != prev else "", str(D)]
        bot = ["", ""]
        prev = g
        for m in COMPARE + ["oracle"]:
            r = b.loc[(g, D, m)] if kind == "boot" else ps.loc[(g, D, m)]
            vd = verdict(r.diff_lo, r.diff_hi)
            tally[m][vd] += 1
            if D <= 200:
                tally_mod[m][vd] += 1
            cells.append(pp(r["diff"]) if vd == "tie" else r"\textbf{" + pp(r["diff"]) + "}")
            bot.append(r"{\scriptsize[" + pp(r.diff_lo) + ", " + pp(r.diff_hi) + "]}")
        lines.append(" & ".join(cells) + r" \\")
        lines.append(" & ".join(bot) + r" \\ \addlinespace[2pt]")
    write("app_paired.tex", "\n".join(lines) + "\n")
    for m in tally:
        for k in ["better", "worse", "tie"]:
            M.put("pair", f"{m}-{k}", "all", 0, str(tally[m][k]))
            M.put("pair", f"{m}-{k}", "mod", 0, str(tally_mod[m][k]))
    M.put("npairkeys", "x", "all", 0, str(len(pkeys)))
    M.put("npairkeys", "x", "mod", 0, str(sum(D <= 200 for _, D, _ in pkeys)))
    for (g, D, m), r in ps.iterrows():
        M.put("dd", m, g, D, pp(r["diff"]))
        M.put("dlo", m, g, D, pp(r.diff_lo))
        M.put("dhi", m, g, D, pp(r.diff_hi))
    # median bootstrap CI half-width of severity on the real streams at D > 0
    bb = boot[(boot.delay > 0)]
    M.put("bwidth", "med", "all", 0, f"{100 * np.median((bb.hi - bb.lo) / 2):.1f}")

    # 95% CIs on seeded groups
    lines = []
    for g, Ds in [("Synthetic", [50, 200, 500, 1000]), ("SynthLong", [1000])]:
        for D in Ds:
            cells = [LABEL[g] if D == Ds[0] else "", str(D)]
            for m in MAIN:
                cells.append(f"{FMT['S'](mean.loc[(g, D, m), 'severity'])}$\\pm${FMT['S'](half.loc[(g, D, m), 'severity'])}")
            lines.append(" & ".join(cells) + r" \\")
    write("app_ci.tex", "\n".join(lines) + "\n")
    # Prop. 1 bound vs observed long-run coverage error of shared ACI at gamma_0
    lines = []
    for ds in REAL + ["Demand-h48", "Demand-h192"]:
        T, g = meta["streams"][ds]["n_eval"], meta["gamma0"][ds]
        cells = [LABEL[ds], f"{g:.2g}", num(T)]
        for D in meta["delays"][ds]:
            bnd = (0.9 + (D + 1) * g) / (g * T) + D * 0.9 / T
            dev = abs(mean.loc[(ds, D, "aci0"), "coverage"] - 0.9)
            cells.append(f"{D}: {dev:.3f}/{bnd:.3f}".replace("0.", "."))
        cells += [""] * (3 + 5 - len(cells))
        lines.append(" & ".join(cells) + r" \\")
    write("app_bound.tex", "\n".join(lines) + "\n")
    # tuned steps per stream and delay (seeded groups: median over seeds)
    lines, prev = [], None
    for g, D in ALL_KEYS + DEMAND + [("SynthLong", 1000)]:
        cells = [LABEL[g] if g != prev else "", str(D)]
        prev = g
        for m in ["aci0", "aci", "iaci", "smith", "daci", "dacic", "oracle"]:
            s = df[(df.group == g) & (df.delay == D) & (df.method == m)].step
            cells.append(f"{1e4 * s.median():.2g}")
        cells.append(f"{1e4 * gamma_deg(D):.2g}" if D else "--")
        cells.append(f"{1e4 * meta['c_star'] * critical_gain(D):.2g}")
        lines.append(" & ".join(cells) + r" \\")
    write("app_steps.tex", "\n".join(lines) + "\n")
    M.save("numbers_extra.tex")


def main():
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(TAB, exist_ok=True)
    meta, sweep, table, sel, boot = load()
    df = per_stream(table)
    mean, half = aggregate(df)
    psyn = paired_synthetic(df)
    keys = main_keys()
    main_marked(mean, boot, psyn, PRINTED)
    cum, fullfrac = fig_hero(meta, table, "hero.pdf")
    print("hero cumulative coverage", cum, "infinite share", fullfrac)
    write("app_Wdeg.tex", rows_for(mean, ["W", "deg"], keys, MAIN, bold_among=[], metric_major=True))
    write("app_UW.tex", rows_for(mean, ["UW"], keys, MAIN))
    lines, onset = pooled_lines(sweep, df)
    fig_pooled(lines, "pooled.pdf")
    write("app_SU.tex", rows_for(mean, ["S", "UW"], ALL_KEYS, MAIN, metric_major=True))
    write("app_worstdeg.tex", rows_for(mean, ["worst", "deg"], ALL_KEYS, MAIN, metric_major=True))
    write("app_Wcov.tex", rows_for(mean, ["W", "cov"], ALL_KEYS, MAIN, bold_among=[], metric_major=True))
    smith_keys = ALL_KEYS + DEMAND
    write("app_smith.tex", rows_for(mean, ["S", "deg", "cov"], smith_keys, ["smith", "smith_u"], bold_among=[],
                                    metric_major=True))
    orig_keys = [("Original", D) for D in [0, 50, 200, 500, 1000]]
    write("app_orig.tex", rows_for(mean, ["S", "deg"], orig_keys, MAIN, metric_major=True))
    macros(mean, half, df, meta, sel, sweep, table)
    extras(mean, half, df, meta, sel, boot, psyn, onset)
    D5 = [0, 50, 200, 500, 1000]
    fig_sweep(sweep, meta, ["Bike"], "sweep_main.pdf", D5)
    fig_sweep(sweep, meta, ["Elec2", "Housing", "Synthetic", "Original"], "sweep_{grp}.pdf", D5)
    fig_sweep_pairs(sweep, meta, ["Demand-h48", "Demand-h192", "SynthLong"], "sweep_genuine_long.pdf")
    df.to_csv(os.path.join(RES, "per_stream.csv"), index=False)
    psyn.to_csv(os.path.join(RES, "paired_seeded.csv"), index=False)


if __name__ == "__main__":
    main()

