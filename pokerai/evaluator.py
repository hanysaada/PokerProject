"""Vectorized poker hand evaluator (5 to 7 cards per hand).

eval_hands(cards[..., k]) -> int array, same leading shape. Higher score = better
hand; equal score = tie. score = category << 20 | five 4-bit tiebreak ranks.

Categories: 0 high card, 1 pair, 2 two pair, 3 trips, 4 straight, 5 flush,
6 full house, 7 quads, 8 straight flush.

Method: every category computes a candidate score (or -1 if it does not apply);
the answer is the maximum, which works because the category sits in the high bits.
"""

import time

import numpy as np

CATEGORY_NAMES = ("high card", "pair", "two pair", "three of a kind", "straight",
                  "flush", "full house", "four of a kind", "straight flush")

_W = (1 << np.arange(13)).astype(np.int64)  # bit weight of each rank

# _HB[m] = index of the highest set bit of the 13-bit mask m (-1 if m == 0)
_HB = np.full(1 << 13, -1, dtype=np.int64)
for _m in range(1, 1 << 13):
    _HB[_m] = _m.bit_length() - 1

_WHEEL = (1 << 12) | 0b1111  # A,2,3,4,5

_CHUNK = 200_000


def _top_digits(mask, k):
    """The k highest ranks set in `mask` (clipped to >= 0) and a validity flag."""
    digits = []
    valid = np.ones(mask.shape, dtype=bool)
    for _ in range(k):
        hb = _HB[mask]
        valid &= hb >= 0
        hbc = np.maximum(hb, 0)
        digits.append(hbc)
        mask = np.where(hb >= 0, mask & ~(1 << hbc), mask)
    return digits, valid


def _straight_high(mask):
    """Highest straight top-rank in a rank mask, or -1 (the wheel counts as 3)."""
    s = mask & (mask >> 1) & (mask >> 2) & (mask >> 3) & (mask >> 4)
    high = np.where(s > 0, _HB[s] + 4, -1)
    wheel = (mask & _WHEEL) == _WHEEL
    return np.where((high < 0) & wheel, 3, high)


def _pack(cat, digits):
    score = np.int64(cat) << 20
    for i, d in enumerate(digits):
        score = score | (d.astype(np.int64) << (16 - 4 * i))
    return score


def _eval_chunk(cards):
    n, k = cards.shape
    ranks = cards >> 2
    suits = cards & 3

    onehot = ranks[:, :, None] == np.arange(13)
    counts = onehot.sum(axis=1, dtype=np.int64)  # (n, 13)
    m1 = (counts >= 1) @ _W
    m2 = (counts >= 2) @ _W
    m3 = (counts >= 3) @ _W
    m4 = (counts >= 4) @ _W

    bits = np.int64(1) << ranks
    # OR (not sum) so a duplicated card cannot carry into a higher rank bit
    suit_masks = np.stack([np.bitwise_or.reduce(np.where(suits == s, bits, 0), axis=1)
                           for s in range(4)], axis=1)
    suit_counts = np.stack([(suits == s).sum(axis=1) for s in range(4)], axis=1)
    flush_suit = suit_counts.argmax(axis=1)
    has_flush = suit_counts.max(axis=1) >= 5
    fm = suit_masks[np.arange(n), flush_suit]

    best = np.full(n, -1, dtype=np.int64)

    def consider(valid, score):
        nonlocal best
        best = np.maximum(best, np.where(valid, score, -1))

    # 0 high card
    d, v = _top_digits(m1, 5)
    consider(v, _pack(0, d))

    # 1 pair
    p = _HB[m2]
    d, v = _top_digits(m1 & ~(1 << np.maximum(p, 0)), 3)
    consider((p >= 0) & v, _pack(1, [np.maximum(p, 0)] + d))

    # 2 two pair
    p1 = _HB[m2]
    p1c = np.maximum(p1, 0)
    rest = m2 & ~(1 << p1c)
    p2 = _HB[rest]
    p2c = np.maximum(p2, 0)
    kick = _HB[m1 & ~(1 << p1c) & ~(1 << p2c)]
    consider((p1 >= 0) & (p2 >= 0) & (kick >= 0),
             _pack(2, [p1c, p2c, np.maximum(kick, 0)]))

    # 3 three of a kind
    t = _HB[m3]
    tc = np.maximum(t, 0)
    d, v = _top_digits(m1 & ~(1 << tc), 2)
    consider((t >= 0) & v, _pack(3, [tc] + d))

    # 4 straight
    sh = _straight_high(m1)
    consider(sh >= 0, _pack(4, [np.maximum(sh, 0)]))

    # 5 flush, 8 straight flush
    d, v = _top_digits(fm, 5)
    consider(has_flush & v, _pack(5, d))
    fsh = _straight_high(fm)
    consider(has_flush & (fsh >= 0), _pack(8, [np.maximum(fsh, 0)]))

    # 6 full house (trips + a different pair-or-better rank)
    pr = _HB[m2 & ~(1 << tc)]
    consider((t >= 0) & (pr >= 0), _pack(6, [tc, np.maximum(pr, 0)]))

    # 7 four of a kind
    q = _HB[m4]
    qc = np.maximum(q, 0)
    kick = _HB[m1 & ~(1 << qc)]
    consider((q >= 0) & (kick >= 0), _pack(7, [qc, np.maximum(kick, 0)]))

    return best


def eval_hands(cards) -> np.ndarray:
    """Score hands given as an int array of shape (..., k), 5 <= k <= 7."""
    cards = np.asarray(cards, dtype=np.int64)
    lead = cards.shape[:-1]
    if cards.shape[-1] < 5:
        raise ValueError("need at least 5 cards per hand")
    flat = cards.reshape(-1, cards.shape[-1])
    out = np.empty(len(flat), dtype=np.int64)
    for i in range(0, len(flat), _CHUNK):
        out[i:i + _CHUNK] = _eval_chunk(flat[i:i + _CHUNK])
    return out.reshape(lead)


def category(score):
    """Hand category (0..8) of a score."""
    return np.asarray(score) >> 20


def showdown(hole_a, hole_b, board):
    """+1 if A wins, -1 if B wins, 0 for a tie. Arrays (..., 2), (..., 2), (..., 5)."""
    hole_a, hole_b, board = (np.asarray(x, dtype=np.int64) for x in (hole_a, hole_b, board))
    sa = eval_hands(np.concatenate([hole_a, board], axis=-1))
    sb = eval_hands(np.concatenate([hole_b, board], axis=-1))
    return np.sign(sa - sb)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n = 1_000_000
    hands = np.argsort(rng.random((n, 52)), axis=1)[:, :7]
    t0 = time.perf_counter()
    eval_hands(hands)
    dt = time.perf_counter() - t0
    print(f"{n:,} 7-card hands in {dt:.2f}s -> {n / dt:,.0f} hands/s")
