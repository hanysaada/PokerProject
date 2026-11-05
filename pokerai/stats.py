"""Bootstrap confidence intervals (V3 section 17.1).

Results are arrays chips[run, deal] (chips per hand for each evaluation deal; a deal is the
pair of seat-swapped games). Non-learning agents have one "run". Resampling draws runs and
deals with replacement; for paired differences the SAME deal indices are used for both agents.
"""

import numpy as np


def _as_2d(x):
    x = np.asarray(x, dtype=float)
    return x[None, :] if x.ndim == 1 else x


def bootstrap_mean_ci(values, resamples: int = 2000, confidence: float = 0.95, seed: int = 0):
    """(mean, low, high) of the mean of a [runs, deals] (or [deals]) array."""
    v = _as_2d(values)
    rng = np.random.default_rng(seed)
    runs, deals = v.shape
    ri = rng.integers(runs, size=(resamples, runs))
    di = rng.integers(deals, size=(resamples, deals))
    means = np.array([v[ri[b]][:, di[b]].mean() for b in range(resamples)])
    a = (1 - confidence) / 2
    return float(v.mean()), float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def bootstrap_diff_ci(a, b, resamples: int = 2000, confidence: float = 0.95, seed: int = 0):
    """(mean, low, high) of mean(a) - mean(b), paired over deals. a, b: [runs, deals] or [deals]."""
    a, b = _as_2d(a), _as_2d(b)
    if a.shape[1] != b.shape[1]:
        raise ValueError("paired difference needs the same evaluation deals")
    rng = np.random.default_rng(seed)
    di = rng.integers(a.shape[1], size=(resamples, a.shape[1]))
    ra = rng.integers(a.shape[0], size=(resamples, a.shape[0]))
    rb = rng.integers(b.shape[0], size=(resamples, b.shape[0]))
    diffs = np.array([a[ra[k]][:, di[k]].mean() - b[rb[k]][:, di[k]].mean() for k in range(resamples)])
    q = (1 - confidence) / 2
    return float(a.mean() - b.mean()), float(np.quantile(diffs, q)), float(np.quantile(diffs, 1 - q))
