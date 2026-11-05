"""Weighted opponent range (hand reading, V3 sections 11.7 and 12.3).

`Range.w[h]` is the probability that the opponent holds combo h (1326 combos). It starts
uniform over combos not blocked by the cards we can see, and after each opponent action
it is reweighted by Bayes' rule:  w[h] <- w[h] * P_model(action | bucket(h), situation).

`branch` gives the range of an opponent who responds with r (a caller's range is not a
raiser's range), and `response_probs` the model's prediction of the response.
"""

import numpy as np

from .buckets import bucket_all
from .cards import blocked_mask


class Range:
    __slots__ = ("w",)

    def __init__(self, w: np.ndarray):
        self.w = w

    @staticmethod
    def uniform(known_cards) -> "Range":
        w = (~blocked_mask(known_cards)).astype(float)
        return Range(w / w.sum())

    def copy(self) -> "Range":
        return Range(self.w.copy())

    def remove_cards(self, cards) -> "Range":
        w = np.where(blocked_mask(cards), 0.0, self.w)
        return Range(_normalize(w, self.w))

    def _likelihood(self, model, situation, cap, action, buckets):
        return model.prob_matrix(situation, cap, buckets)[:, action]

    def observe(self, model, situation: int, cap: bool, action: int, buckets) -> "Range":
        """Bayes update after the opponent took `action` (buckets = bucket_all(current board))."""
        return Range(_normalize(self.w * self._likelihood(model, situation, cap, action, buckets), self.w))

    def response_probs(self, model, situation: int, cap: bool, buckets) -> np.ndarray:
        """P(response) = sum_h w[h] * P_model(response | bucket(h), situation)."""
        p = self.w @ model.prob_matrix(situation, cap, buckets)
        return p / p.sum()

    def branch(self, model, situation: int, cap: bool, response: int, buckets) -> "Range":
        """b_r(h) proportional to b(h) * P_model(r | bucket(h), situation)."""
        return self.observe(model, situation, cap, response, buckets)

    def bucket_mass(self, buckets, num_buckets: int = None) -> np.ndarray:
        if num_buckets is None:
            from . import buckets as _b
            num_buckets = _b.num_buckets()
        ok = buckets >= 0
        return np.bincount(buckets[ok], weights=self.w[ok], minlength=num_buckets)


def _normalize(w, fallback):
    s = w.sum()
    if s <= 0:
        # cannot happen with floored models; keep the previous range rather than divide by 0
        s2 = fallback.sum()
        return fallback / s2
    return w / s


def read_range(model, my_hole, pub, opp: int) -> Range:
    """Rebuild the opponent's range for the current hand by replaying its actions so far.

    Uses only public information plus our own hole cards. Each action is scored with the
    buckets of the board that was visible when it was taken.
    """
    from .engine import BOARD_LEN
    rng = Range.uniform(list(my_hole))
    shown = 0
    for e in pub.history:
        n = BOARD_LEN[e.street]
        if n > shown:
            rng = rng.remove_cards(pub.board[shown:n])
            shown = n
        if e.player == opp:
            rng = rng.observe(model, e.situation, e.cap, e.action, bucket_all(pub.board[:n], model.num_buckets))
    if len(pub.board) > shown:
        rng = rng.remove_cards(pub.board[shown:])
    return rng
