"""Data streams for the label-delay study.

Each loader returns a Stream: nonconformity scores for a calibration window and
for the deployment stream, plus a function mapping a threshold q_t to the size
of the prediction set at time t. The base model is trained once on the first
part of the data and then frozen, as in a typical deployment.
"""
import os
from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

os.environ.setdefault("SCIKIT_LEARN_DATA", os.path.join(os.environ.get("TEMP", "."), "skd"))

TRAIN_FRAC = 0.15
CAL_FRAC = 0.05
MIN_CAL = 1000


@dataclass
class Stream:
    name: str
    task: str                  # "reg" or "clf"
    cal_scores: np.ndarray     # scores on calibration window
    scores: np.ndarray         # true-label scores on deployment stream
    size_fn: Callable          # (q array over stream) -> set size array
    extra: dict


def _split(n):
    n_tr = int(TRAIN_FRAC * n)
    n_cal = max(int(CAL_FRAC * n), MIN_CAL)
    return n_tr, n_tr + n_cal


def _regression_stream(name, X, y, seed=0, gap=0):
    """gap > 0 skips that many rows after training and after calibration, so that no
    calibration score or training row uses a label not yet revealed (h-step forecasts)."""
    n_tr, n_cal = _split(len(y) - 2 * gap)
    model = HistGradientBoostingRegressor(random_state=seed).fit(X[:n_tr], y[:n_tr])
    res = np.abs(y - model.predict(X))

    def size_fn(q):
        return 2.0 * q  # interval width; inf when q is inf

    return Stream(name, "reg", res[n_tr + gap:n_cal + gap], res[n_cal + 2 * gap:], size_fn,
                  {"n_train": n_tr, "y_std": float(np.std(y[:n_tr]))})


def _classification_stream(name, X, y, seed=0):
    n_tr, n_cal = _split(len(y))
    model = HistGradientBoostingClassifier(random_state=seed).fit(X[:n_tr], y[:n_tr])
    P = model.predict_proba(X)
    cls_scores = 1.0 - P                           # LAC score for each candidate label
    true_scores = cls_scores[np.arange(len(y)), y]
    stream_cls = cls_scores[n_cal:]

    def size_fn(q):
        return (stream_cls <= q[:, None]).sum(axis=1).astype(float)

    return Stream(name, "clf", true_scores[n_tr:n_cal], true_scores[n_cal:], size_fn,
                  {"n_train": n_tr, "acc": float((P[n_cal:].argmax(1) == y[n_cal:]).mean())})


def load_elec2():
    from sklearn.datasets import fetch_openml
    df = fetch_openml(data_id=151, as_frame=True).frame
    y = (df["class"].astype(str) == "UP").astype(int).to_numpy()
    X = df.drop(columns=["class"]).astype(float).to_numpy()  # rows are in time order
    return _classification_stream("Elec2", X, y)


def load_bike():
    from sklearn.datasets import fetch_openml
    df = fetch_openml(data_id=42712, as_frame=True).frame
    y = np.log1p(df["count"].astype(float).to_numpy())
    X = df.drop(columns=["count"])
    for c in X.columns:
        if str(X[c].dtype) == "category":
            X[c] = X[c].cat.codes
    return _regression_stream("Bike", X.astype(float).to_numpy(), y)  # hourly, time order


def load_housing():
    from sklearn.datasets import fetch_california_housing
    X, y = fetch_california_housing(return_X_y=True)
    order = np.argsort(-X[:, 7], kind="stable")  # east-to-west rollout (longitude)
    return _regression_stream("Housing", X[order], y[order])


def load_demand(h):
    """Genuine label delay: forecast NSW electricity demand h half-hours ahead.

    The forecast for row i is issued at time i and its outcome d[i+h] is observed at
    time i+h, i.e. it can update the predictor from step i+h on: label delay D = h-1.
    """
    from sklearn.datasets import fetch_openml
    df = fetch_openml(data_id=151, as_frame=True).frame
    d = df["nswdemand"].astype(float).to_numpy()
    period = df["period"].astype(float).to_numpy()
    day = df["day"].astype("category").cat.codes.to_numpy().astype(float)
    price = df["nswprice"].astype(float).to_numpy()
    vic = df["vicdemand"].astype(float).to_numpy()
    lags = [0, 1, 2, 48, 336]
    i = np.arange(max(lags), len(d) - h)
    X = np.column_stack([d[i - k] for k in lags] + [price[i], vic[i], period[i + h], day[i + h]])
    s = _regression_stream(f"Demand-h{h}", X, d[i + h], gap=h)
    s.extra["delay"] = h - 1
    return s


def load_synthetic(seed, T=20000, prefix="Synthetic"):
    """Heteroscedastic regression with an abrupt noise jump then a slow drift."""
    rng = np.random.default_rng(seed)
    n = int(T / (1 - TRAIN_FRAC - CAL_FRAC))
    X = rng.uniform(-2, 2, size=(n, 3))
    t = np.arange(n) / n
    scale = np.ones(n)
    scale[t >= 0.40] = 2.0                                    # abrupt shift
    ramp = (t >= 0.65)
    scale[ramp] = 2.0 - 1.5 * (t[ramp] - 0.65) / 0.35        # gradual recovery
    mean_shift = np.where(t >= 0.80, 0.8, 0.0)               # covariate-conditional bias
    f = np.sin(2 * X[:, 0]) + 0.5 * X[:, 1] ** 2
    y = f + mean_shift * X[:, 2] + scale * (0.3 + 0.2 * np.abs(X[:, 0])) * rng.standard_normal(n)
    return _regression_stream(f"{prefix}-{seed}", X, y, seed=seed)


def load_regime(seed, T=20000, prefix="Synthetic", mean_regime=2000):
    """Heteroscedastic regression whose noise scale and covariate-dependent bias switch at
    random times (geometric regime lengths, mean `mean_regime` steps) throughout the stream,
    so any prefix used for tuning contains the same kind of drift as the rest."""
    rng = np.random.default_rng(seed)
    n = int(T / (1 - TRAIN_FRAC - CAL_FRAC))
    X = rng.uniform(-2, 2, size=(n, 3))
    scale, bias = np.empty(n), np.empty(n)
    t = 0
    while t < n:
        L = int(rng.geometric(1 / mean_regime))
        scale[t:t + L] = rng.choice([0.5, 1.0, 2.0, 3.0])
        bias[t:t + L] = rng.choice([-0.8, 0.0, 0.8])
        t += L
    f = np.sin(2 * X[:, 0]) + 0.5 * X[:, 1] ** 2
    y = f + bias * X[:, 2] + scale * (0.3 + 0.2 * np.abs(X[:, 0])) * rng.standard_normal(n)
    return _regression_stream(f"{prefix}-{seed}", X, y, seed=seed)


REAL = {"Elec2": load_elec2, "Bike": load_bike, "Housing": load_housing}
