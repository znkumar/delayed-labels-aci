"""Experiments for the DAI-27 short paper (results/short/*.json).

Protocol (frozen after revision 2)
- Each deployment stream is split into a tuning prefix (first 20%) and an evaluation
  segment (the rest). Methods run continuously over both; all reported metrics use the
  evaluation segment only.
- Every deployable method's step is chosen by one fixed rule, applied at the TRUE delay D:
  among grid steps whose prefix run issues no forced full set, the lowest mean prefix
  interval score. This tunes shared ACI ("aci"), interleaved ACI, Smith ACI, and the gamma_0
  of both DA-ACI variants (whose effective step is min(gamma_0, cap(D))).
- "aci0" is shared ACI with the step chosen by the same rule at D = 0 (a delay-free backtest).
- DA-ACI (main): cap(D) = gamma_deg(D) = alpha / ((1 - alpha)(D + 1)), parameter-free.
  DA-ACI-c (ablation): cap(D) = c * gamma_c(D), with c chosen on synthetic seeds 100-119
  (never evaluated) by mean severity over D > 0 and over every grid gamma_0.
- Oracle ACI: the grid step with the lowest severity on the evaluation segment at the true
  delay (hindsight; not deployable; searches the 13-point grid only).
- Real and Demand streams: moving-block bootstrap (block 500) CIs for severity, and paired
  CIs (same resampled blocks) for DA-ACI minus each other method.
"""
import json
import math
import os
import time
from collections import defaultdict

import numpy as np
from joblib import Parallel, delayed

import streams
from methods import critical_gain, degenerate_gain, local_coverage, run

ALPHA = 0.1
WINDOW = 500
PREFIX = 0.2
WORST_FRAC = 0.05
GRID = [float(f"{g:.3g}") for g in np.logspace(-4, -1, 13)]
DELAYS = [0, 50, 200, 500, 1000]
C_GRID = [1 / 32, 1 / 16, 1 / 8, 0.25, 0.5, 1.0]  # reviewer grid {1/4, 1/2, 1}, extended downward
EVAL_SEEDS = list(range(20))
SELECT_SEEDS = list(range(100, 120))
LONG_T = 100_000
HORIZONS = [48, 192]
SWEEP = ["aci", "iaci", "smith", "smith_u"]
DEPLOYABLE = ["rolling", "aci0", "aci", "iaci", "smith", "smith_u", "daci", "dacic"]
BOOT_B, BLOCK = 1000, 500
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "short")


def acf_period(lc):
    """Dominant oscillation period of windowed coverage (first ACF peak after the first zero)."""
    x = lc - lc.mean()
    n = len(x)
    if n < 10 or not np.any(x):
        return None, None
    f = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf /= acf[0]
    neg = np.where(acf < 0)[0]
    if len(neg) == 0 or neg[0] >= n // 2:
        return None, None
    lag = neg[0] + int(np.argmax(acf[neg[0]:n // 2]))
    return int(lag), float(acf[lag])


def severity_of(miss):
    """Mean shortfall below 1 - alpha of the worst 5% of windows, from informative misses."""
    lc = local_coverage(miss, WINDOW)
    shortfall = np.clip(1 - ALPHA - lc, 0, None)
    k = math.ceil(WORST_FRAC * len(lc))
    return float(np.partition(shortfall, len(lc) - k)[-k:].mean())


def evaluate(stream, q, err):
    n = len(err)
    p = int(PREFIX * n)
    reg = stream.task == "reg"
    raw = stream.size_fn(q)
    empty = raw <= 0
    sizes = np.maximum(raw, 0.0)
    cap = 2 * stream.cal_scores.max() if reg else np.inf
    capped = np.minimum(sizes, cap)
    if reg:  # interval score of [yhat - q, yhat + q] (Gneiting & Raftery 2007)
        iscore = capped + (2 / ALPHA) * np.maximum(stream.scores - np.maximum(q, 0), 0)
    else:    # set analogue for classification
        iscore = capped + (1 / ALPHA) * err
    e = err[p:]
    full = np.isposinf(q[p:])         # full label space / infinite interval forced by alpha_t <= 0
    # Window metrics use informative coverage: a forced full set never counts as covering.
    miss = np.maximum(e, full)
    lc = local_coverage(miss, WINDOW)
    period, acf = acf_period(lc)
    return {
        "prefix_score": float(iscore[:p].mean()),
        "prefix_full": float(np.isposinf(q[:p]).mean()),
        "severity": severity_of(miss),
        "uw": float(np.mean(lc < 1 - ALPHA - 0.05)),
        "worst": float(lc.min()),
        "coverage": float(1 - e.mean()),
        "width": float(capped[p:].mean()),
        "inf": float(full.mean()),
        "empty": float(empty[p:].mean()),
        "degenerate": float((full | empty[p:]).mean()),
        "n_eval": int(len(e)),
        "period": period, "acf": acf,
    }


def job(stream, method, param, D, label=None):
    q, err = run(stream.cal_scores, stream.scores, method, D, ALPHA, param)
    m = evaluate(stream, q, err)
    step = param
    if method == "daci":
        c, g0 = param
        step = min(g0, c * critical_gain(D))
    m.update(dataset=stream.name, method=label or method, base=method, step=step, delay=D)
    return m


def save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1)


def prefix_rule(rows):
    """The fixed tuning rule: an infinite interval (or forced full set) has infinite interval
    score, so only steps whose prefix run issues none are eligible; among those, the lowest mean
    interval score wins. If no step is eligible, the smallest step is used."""
    ok = [r for r in rows if r["prefix_full"] == 0]
    if not ok:
        return min(rows, key=lambda r: r["step"])
    return min(ok, key=lambda r: r["prefix_score"])


def caps(D, c_star):
    return {"daci": degenerate_gain(D, ALPHA), "dacic": c_star * critical_gain(D)}


def tune(sweep, c_star):
    """Apply the prefix rule at the true delay to every deployable method; add aci0 and the oracle."""
    by = defaultdict(list)
    for r in sweep:
        by[(r["dataset"], r["delay"])].append(r)
    gamma0 = {ds: prefix_rule([r for r in rows if r["method"] == "aci"])["step"]
              for (ds, D), rows in by.items() if D == 0}
    picks = []
    for (ds, D), rows in sorted(by.items()):
        aci = [r for r in rows if r["method"] == "aci"]
        add = lambda name, r: picks.append({**r, "method": name})
        add("aci0", next(r for r in aci if r["step"] == gamma0[ds]))
        add("aci", prefix_rule(aci))
        for m in ["iaci", "smith", "smith_u"]:  # at D = 0 all three coincide with ACI
            cand = [r for r in rows if r["method"] == m] if D > 0 else aci
            if cand:
                add(m, prefix_rule(cand))
        for v, cap in caps(D, c_star).items():   # effective step min(gamma_0, cap)
            add(v, prefix_rule([r for r in aci if r["step"] < cap] +
                               [r for r in rows if r["method"] == f"{v}_cap"]))
        add("oracle", min(aci, key=lambda r: r["severity"]))
    return gamma0, picks


def informative_miss(stream, base, step, D):
    q, err = run(stream.cal_scores, stream.scores, base, D, ALPHA, step)
    p = int(PREFIX * len(err))
    return np.maximum(err[p:], np.isposinf(q[p:])).astype(float)


def bootstrap(stream, D, configs, seed):
    """Moving-block bootstrap of severity, with the same resampled blocks for every method."""
    miss = {m: informative_miss(stream, b, s, D) for m, (b, s) in configs.items()}
    n = len(next(iter(miss.values())))
    rng = np.random.default_rng(seed)
    nb = math.ceil(n / BLOCK)
    off = np.arange(BLOCK)
    boot = {m: np.empty(BOOT_B) for m in miss}
    for b in range(BOOT_B):
        idx = (rng.integers(0, n - BLOCK + 1, size=nb)[:, None] + off).ravel()[:n]
        for m, x in miss.items():
            boot[m][b] = severity_of(x[idx])
    out = []
    for m, x in miss.items():
        row = {"dataset": stream.name, "delay": D, "method": m, "severity": severity_of(x),
               "lo": float(np.percentile(boot[m], 2.5)), "hi": float(np.percentile(boot[m], 97.5))}
        if m != "daci":
            d = boot["daci"] - boot[m]
            row.update(diff=severity_of(miss["daci"]) - row["severity"],
                       diff_lo=float(np.percentile(d, 2.5)), diff_hi=float(np.percentile(d, 97.5)))
        out.append(row)
    return out


def main():
    t0 = time.time()
    real = [f() for f in streams.REAL.values()]
    synth = [streams.load_regime(s) for s in EVAL_SEEDS]
    genuine = [streams.load_demand(h) for h in HORIZONS]
    long = [streams.load_regime(s, T=LONG_T, prefix="SynthLong") for s in EVAL_SEEDS]
    orig = [streams.load_synthetic(s, prefix="Original") for s in EVAL_SEEDS]
    select = [streams.load_regime(s) for s in SELECT_SEEDS]
    injected = real + synth + orig
    delays = {s.name: DELAYS for s in injected}
    delays.update({s.name: [0, s.extra["delay"]] for s in genuine})
    delays.update({s.name: [0, 1000] for s in long})
    evaluated = injected + genuine + long
    methods_for = {s.name: SWEEP for s in real + synth + genuine}
    methods_for.update({s.name: ["aci", "iaci", "smith"] for s in long + orig})
    print(f"streams built in {time.time() - t0:.0f}s", flush=True)

    # 1. cap factor c of the DA-ACI-c ablation (frozen; reused if already selected)
    sel_path = os.path.join(OUT, "select.json")
    if os.path.exists(sel_path):
        sel_saved = json.load(open(sel_path))
        c_star = sel_saved["c_star"]
        print("reusing c* =", c_star, flush=True)
    else:
        sel = Parallel(n_jobs=-1)(delayed(job)(s, "daci", (c, g), D, f"daci_c{c}")
                                  for s in select for c in C_GRID for g in GRID for D in DELAYS[1:])
        by_c = {c: float(np.mean([r["severity"] for r in sel if r["method"] == f"daci_c{c}"])) for c in C_GRID}
        c_star = min(by_c, key=by_c.get)
        sel_saved = {"rows": sel, "severity_by_c": by_c, "c_star": c_star}
        save("select.json", sel_saved)

    # 2. step sweeps (D = 0 rows of ACI also serve as the delay-free backtest), cap runs, rolling CP
    jobs = [(s, m, g, D) for s in evaluated for D in delays[s.name] for m in methods_for[s.name] for g in GRID
            if not (D == 0 and m != "aci")]
    jobs += [(s, "aci", cap, D, f"{v}_cap") for s in evaluated for D in delays[s.name]
             for v, cap in caps(D, c_star).items() if cap <= max(GRID)]
    jobs += [(s, "rolling", None, D) for s in evaluated for D in delays[s.name]]
    print(f"{len(jobs)} runs", flush=True)
    sweep = Parallel(n_jobs=-1, batch_size=4)(delayed(job)(*j) for j in jobs)
    rolling = [r for r in sweep if r["method"] == "rolling"]
    sweep = [r for r in sweep if r["method"] != "rolling"]
    gamma0, picks = tune(sweep, c_star)
    table = rolling + picks
    print(f"sweep done, {time.time() - t0:.0f}s", flush=True)

    # 3. block-bootstrap CIs on the real and genuine-delay streams
    by_name = {s.name: s for s in real + genuine}
    configs = defaultdict(dict)
    for r in table:
        if r["dataset"] in by_name:
            base = "aci" if r["base"].endswith("_cap") else r["base"]
            configs[(r["dataset"], r["delay"])][r["method"]] = (base, r["step"])
    boot = Parallel(n_jobs=-1)(delayed(bootstrap)(by_name[ds], D, cfg, 1000 + i)
                               for i, ((ds, D), cfg) in enumerate(sorted(configs.items())))
    boot = [r for rows in boot for r in rows]
    print(f"bootstrap done, {time.time() - t0:.0f}s", flush=True)

    save("sweep.json", [r for r in sweep if not r["method"].endswith("_cap")])
    save("table.json", table)
    save("bootstrap.json", boot)
    save("meta.json", {
        "alpha": ALPHA, "window": WINDOW, "prefix": PREFIX, "worst_frac": WORST_FRAC, "grid": GRID,
        "delays": delays, "gamma0": gamma0, "c_star": c_star, "long_T": LONG_T,
        "boot_B": BOOT_B, "block": BLOCK,
        "streams": {s.name: {"task": s.task, "n_stream": len(s.scores), "n_cal": len(s.cal_scores),
                             "n_eval": len(s.scores) - int(PREFIX * len(s.scores)),
                             "cap": float(2 * s.cal_scores.max()) if s.task == "reg" else None,
                             **{k: v for k, v in s.extra.items() if isinstance(v, (int, float))}}
                    for s in evaluated + select},
    })
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
