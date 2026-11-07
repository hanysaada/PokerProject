"""Opponent models: P_true, P_default and P_learned share one interface.

A model is a table over (situation, bucket) -> probabilities of [fold, call/check, raise/bet].
  situation 0     = nobody has bet: legal actions check / bet (fold has probability 0)
  situations 1..4 = facing a bet (1 + 2*earlier_raise + river): fold / call / raise
At the raise limit (`cap=True`) raise is removed and fold/call are scaled up to 100%.

  TableModel   - fixed table (P_default, P_true)
  LearnedModel - P_learned = (alpha * P_default + counts) / (alpha + N) per row (V3 11.2)
"""

import json
import os

import numpy as np

from . import buckets
from .engine import NUM_SITUATIONS

V3_BUCKET_MIDPOINTS = np.array([0.1, 0.3, 0.5, 0.7, 0.9])   # strength quantile of V3's 5 buckets


def bucket_midpoints(n: int) -> np.ndarray:
    return (np.arange(n) + 0.5) / n


def interp_buckets(values5, n: int) -> np.ndarray:
    """Values given for V3's 5 buckets -> n buckets, by linear interpolation at each bucket's
    strength-quantile midpoint (clamped at the ends). Exact identity for n = 5."""
    values5 = np.asarray(values5, dtype=float)
    x = bucket_midpoints(n)
    if values5.ndim == 1:
        return np.interp(x, V3_BUCKET_MIDPOINTS, values5)
    return np.stack([np.interp(x, V3_BUCKET_MIDPOINTS, values5[:, j]) for j in range(values5.shape[1])], axis=1)

CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config")


def _apply_cap(p: np.ndarray) -> np.ndarray:
    q = p.copy()
    q[..., 2] = 0.0
    return q / q.sum(axis=-1, keepdims=True)


class OpponentModel:
    """Interface: `table()` returns the current float[5 situations, num_buckets, 3] table.
    A model carries its own bucket count, so the agent and the opponent may use different ones."""

    def table(self) -> np.ndarray:
        raise NotImplementedError

    @property
    def num_buckets(self) -> int:
        return self.table().shape[1]

    def probs(self, situation: int, bucket: int, cap: bool = False) -> np.ndarray:
        p = self.table()[situation, bucket]
        return _apply_cap(p) if cap else p.copy()

    def prob_matrix(self, situation: int, cap: bool, buckets: np.ndarray) -> np.ndarray:
        """float[n, 3] for an array of buckets. Entries with bucket < 0 (blocked) get zeros."""
        rows = self.table()[situation]
        if cap:
            rows = _apply_cap(rows)
        b = np.asarray(buckets)
        out = rows[np.maximum(b, 0)]
        out[b < 0] = 0.0
        return out


class TableModel(OpponentModel):
    def __init__(self, table: np.ndarray, name: str = ""):
        table = np.asarray(table, dtype=float)
        if table.ndim != 3 or table.shape[0] != NUM_SITUATIONS or table.shape[2] != 3:
            raise ValueError(f"bad table shape {table.shape}")
        self._table = table
        self._table.setflags(write=False)
        self.name = name

    def table(self) -> np.ndarray:
        return self._table


class LearnedModel(OpponentModel):
    def __init__(self, prior: OpponentModel, alpha: float, name: str = "P_learned"):
        self.prior = prior.table().copy()
        self.alpha = float(alpha)
        self.counts = np.zeros_like(self.prior)
        # fold/call decisions taken AT the raise cap (raise impossible), kept apart for the
        # cap-corrected estimator (PROJECT_PLAN section 16); all zero under the frozen V3 counting
        self.cap_counts = np.zeros(self.prior.shape[:2] + (2,))
        self.name = name
        self._cache = None

    def table(self) -> np.ndarray:
        if self._cache is None:
            n = self.counts.sum(axis=-1, keepdims=True)
            t = (self.alpha * self.prior + self.counts) / (self.alpha + n)
            if self.cap_counts.any():
                # Raise share from decisions where raising was allowed; cap decisions only
                # inform how the rest splits between fold and call.
                fc = self.alpha * self.prior[..., :2] + self.counts[..., :2] + self.cap_counts
                t = t.copy()
                t[..., :2] = (1.0 - t[..., 2:3]) * fc / fc.sum(axis=-1, keepdims=True)
            self._cache = t
        return self._cache

    def add_cap(self, situation: int, bucket_weights: np.ndarray, action: int) -> None:
        """A fold/call observed at the raise cap (cap-corrected counting)."""
        if action not in (0, 1):
            raise ValueError("only fold/call are possible at the raise cap")
        self.cap_counts[situation, :, action] += bucket_weights
        self._cache = None

    def add(self, situation: int, bucket_weights: np.ndarray, action: int) -> None:
        """Add one observation of `action`, spread over buckets by `bucket_weights` (sums to 1)."""
        self.counts[situation, :, action] += bucket_weights
        self._cache = None

    def fade(self, factor: float) -> None:
        """count <- factor * count (V3 E8: fading old observations for a style-switching opponent)."""
        self.counts *= factor
        self.cap_counts *= factor
        self._cache = None

    def num_observations(self) -> float:
        return float(self.counts.sum() + self.cap_counts.sum())

    def copy(self) -> "LearnedModel":
        m = LearnedModel.__new__(LearnedModel)
        m.prior = self.prior.copy()
        m.alpha = self.alpha
        m.counts = self.counts.copy()
        m.cap_counts = self.cap_counts.copy()
        m.name = self.name
        m._cache = None
        return m


def load_p_default(path: str = None, num_buckets: int = None) -> TableModel:
    """V3's P_default. For a bucket count other than 5 the rows are interpolated (interp_buckets)."""
    n = buckets.num_buckets() if num_buckets is None else num_buckets
    with open(path or os.path.join(CONFIG_DIR, "p_default.json")) as f:
        d = json.load(f)
    facing = interp_buckets(np.array(d["facing_bet_fold_call_raise"], dtype=float), n)
    nobody = interp_buckets(np.array(d["nobody_bet_check_bet"], dtype=float), n)
    t = np.zeros((NUM_SITUATIONS, n, 3))
    t[0, :, 1] = nobody[:, 0]
    t[0, :, 2] = nobody[:, 1]
    for s in range(1, NUM_SITUATIONS):
        t[s] = facing
    t /= t.sum(axis=-1, keepdims=True)
    return TableModel(t, "P_default")


def equal_probability_model(num_buckets: int = None) -> TableModel:
    """V3 10.1 / E6: every legal action equally likely (check/bet 1/2 each, fold/call/raise 1/3 each)."""
    n = buckets.num_buckets() if num_buckets is None else num_buckets
    t = np.zeros((NUM_SITUATIONS, n, 3))
    t[0, :, 1:] = 0.5
    t[1:] = 1.0 / 3.0
    return TableModel(t, "equal_probability")


def total_variation(a: OpponentModel, b: OpponentModel, weights: np.ndarray = None) -> float:
    """Model error (V3 17.5): half the L1 distance per row, averaged with `weights` [5, B]."""
    d = 0.5 * np.abs(a.table() - b.table()).sum(axis=-1)
    if weights is None:
        return float(d.mean())
    w = np.asarray(weights, dtype=float)
    return float((d * w).sum() / w.sum())
