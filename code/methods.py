"""Online conformal methods with delayed label feedback.

Convention: the label of stream step j becomes available at step j + D + 1,
so D = 0 is the standard online setting (feedback before the next prediction).
Every method outputs a threshold q_t; the prediction set at step t is
{y : s_t(y) <= q_t} and the miscoverage indicator is err_t = 1[s_t > q_t].
"""
import math

import numpy as np

WINDOW = 1000


def conformal_quantile(scores, beta):
    """Finite-sample split-conformal quantile at level beta (may be +-inf)."""
    m = len(scores)
    if beta <= 0:
        return -np.inf
    k = math.ceil((m + 1) * beta)
    if k > m:
        return np.inf
    return np.partition(scores, k - 1)[k - 1]


def _window(pool, n_cal, t, D):
    end = n_cal + t - D            # pool indices < end are labelled at step t
    end = min(max(end, n_cal), len(pool))
    return pool[max(0, end - WINDOW):end]


GAMMA0 = 0.005  # ACI default step size of Gibbs & Candes (2021)


def critical_gain(D):
    """Largest gain for which x_{t+1} = x_t - g x_{t-D} is stable: 2 sin(pi / (4D + 2))."""
    return 2 * math.sin(math.pi / (4 * D + 2))


def degenerate_gain(D, alpha=0.1):
    """Largest step for which D+1 consecutive delayed misses cannot drive alpha_t from alpha to 0
    (post-hoc heuristic)."""
    return alpha / ((1 - alpha) * (D + 1))


def delay_aware_gamma(D, c=0.5, gamma0=GAMMA0):
    return min(gamma0, c * critical_gain(D))


def run(cal, scores, method, D, alpha=0.1, param=None):
    if method == "daci":                      # delay-aware ACI: step size shrunk with D
        c, gamma0 = param if isinstance(param, tuple) else (param, GAMMA0)
        return run(cal, scores, "aci", D, alpha, delay_aware_gamma(D, c, gamma0))
    T = len(scores)
    pool = np.concatenate([cal, scores])
    n_cal = len(cal)
    q = np.empty(T)
    err = np.empty(T)

    if method == "static":
        q[:] = conformal_quantile(cal, 1 - alpha)
        err[:] = scores > q
        return q, err

    if method == "rolling":
        for t in range(T):
            q[t] = conformal_quantile(_window(pool, n_cal, t, D), 1 - alpha)
            err[t] = scores[t] > q[t]
        return q, err

    if method == "aci":                       # Gibbs & Candes (2021), delayed updates
        gamma = param
        a = alpha
        for t in range(T):
            j = t - 1 - D                     # newest step whose label just arrived
            if j >= 0:
                a = a + gamma * (alpha - err[j])
            q[t] = conformal_quantile(_window(pool, n_cal, t, D), 1 - a)
            err[t] = scores[t] > q[t]
        return q, err

    if method == "iaci":                      # interleaved ACI: one state per phase t mod (D+1)
        gamma = param
        a = np.full(D + 1, alpha)
        for t in range(T):
            k = t % (D + 1)
            j = t - 1 - D                     # same phase as t, so it updates state k
            if j >= 0:
                a[k] += gamma * (alpha - err[j])
            q[t] = conformal_quantile(_window(pool, n_cal, t, D), 1 - a[k])
            err[t] = scores[t] > q[t]
        return q, err

    if method in ("smith", "smith_u"):        # Smith-predictor ACI: predicted miss rate now, correct on arrival
        gamma = param                         # "smith" predicts clip(alpha_t, 0, 1); "smith_u" predicts alpha_t
        lo, hi = (0.0, 1.0) if method == "smith" else (-np.inf, np.inf)
        a = np.full(T, alpha)                 # a[t] = working level used at step t
        for t in range(T):
            j = t - 1 - D
            if t > 0:
                a[t] = a[t - 1]
                if j >= 0:
                    a[t] += gamma * (alpha - min(max(a[t - 1], lo), hi)) + gamma * (min(max(a[j], lo), hi) - err[j])
            q[t] = conformal_quantile(_window(pool, n_cal, t, D), 1 - a[t])
            err[t] = scores[t] > q[t]
        return q, err

    if method == "qt":                    # quantile tracker (P-control), delayed updates
        eta = param * np.max(cal)
        qt = conformal_quantile(cal, 1 - alpha)
        for t in range(T):
            j = t - 1 - D
            if j >= 0:
                qt = qt + eta * (err[j] - alpha)
            q[t] = qt
            err[t] = scores[t] > q[t]
        return q, err

    raise ValueError(method)


def local_coverage(err, w=500):
    c = np.concatenate([[0.0], np.cumsum(1 - err)])
    return (c[w:] - c[:-w]) / w


def metrics(err, sizes, alpha=0.1, w=500, tol=0.05, size_cap=None):
    lc = local_coverage(err, w)
    empty = sizes <= 0
    sizes = np.maximum(sizes, 0.0)  # an empty set (q = -inf) has size 0
    finite = np.isfinite(sizes)
    capped = np.minimum(sizes, size_cap) if size_cap is not None else sizes
    return {
        "size_mean_capped": float(capped.mean()),
        "coverage": float(1 - err.mean()),
        "local_viol": float(np.mean(lc < 1 - alpha - tol)),   # share of windows under-covering
        "local_over": float(np.mean(lc > 1 - alpha + tol)),
        "worst_local": float(lc.min()),
        "local_sd": float(lc.std()),
        "size_median": float(np.median(sizes)),
        "size_mean_finite": float(sizes[finite].mean()) if finite.any() else float("nan"),
        "inf_frac": float(1 - finite.mean()),                  # full label space / infinite interval
        "empty_frac": float(empty.mean()),
    }
