"""Hand-strength buckets (V3 section 7).

Strength of a hand on a street = its equity against a uniformly random opponent hand, with
the rest of the board dealt at random, using only the cards visible on that street. Bucket
limits are that street's quantiles (B buckets -> each holds ~1/B of hands), computed once from
a calibration sample and saved in data/. Buckets depend only on the cards, never on P_learned.

The bucket count B is a parameter (config "num_buckets", default 5 as in V3). The data file
stores a fine grid of 1001 equity quantiles per street, so any B uses the same calibration;
call set_num_buckets(B) before playing (it clears the caches).

Equity for ALL 1326 hole-card combos on a board is computed at once:
  river : exact (every opponent combo), via sorted scores + a correction for card overlap
  turn  : exact, averaged over every possible river card
  flop  : averaged over FLOP_RUNOUTS (turn, river) runouts drawn with a seed derived from the
          board, so the result is deterministic (same board -> same buckets, always)
  pre   : precomputed table (one value per combo), built once by `build`

Build the data files once:  python3 -m pokerai.buckets build
"""

import json
import os
import sys
import time
from functools import lru_cache

import numpy as np

from .cards import COMBOS, NUM_COMBOS, blocked_mask, combo_index
from .evaluator import eval_hands

NUM_BUCKETS = 5                      # current bucket count; change only via set_num_buckets()
BUCKET_NAMES = ("VW", "W", "M", "S", "VS")   # names for the default 5 buckets
FLOP_RUNOUTS = 60

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
PREFLOP_FILE = os.path.join(DATA_DIR, "preflop_equity.npy")
CUTOFF_FILE = os.path.join(DATA_DIR, "bucket_cutoffs.json")

# _CARD_ROWS[c] = indices of the 51 combos containing card c
_CARD_ROWS = np.array([np.nonzero((COMBOS == c).any(axis=1))[0] for c in range(52)], dtype=np.int64)
_A = COMBOS[:, 0]
_B = COMBOS[:, 1]


def river_equity_all(board) -> np.ndarray:
    """Exact equity of every combo on a 5-card board vs a uniform random opponent combo.

    Returns float[1326]; combos blocked by the board get NaN.
    """
    board = np.asarray(board, dtype=np.int64)
    valid = ~blocked_mask(board)
    hands = np.concatenate([COMBOS, np.broadcast_to(board, (NUM_COMBOS, 5))], axis=1)
    s = eval_hands(hands)
    s = np.where(valid, s, -1)

    vs = np.sort(s[valid])
    lower_all = np.searchsorted(vs, s, side="left")
    equal_all = np.searchsorted(vs, s, side="right") - lower_all          # includes the combo itself

    rows_s = s[_CARD_ROWS]                                                # (52, 51)
    rows_v = valid[_CARD_ROWS]

    def row_counts(cards_):
        rs, rv = rows_s[cards_], rows_v[cards_]                           # (1326, 51)
        lower = ((rs < s[:, None]) & rv).sum(axis=1)
        equal = ((rs == s[:, None]) & rv).sum(axis=1)
        return lower, equal, rv.sum(axis=1)

    la, ea, na = row_counts(_A)
    lb, eb, nb = row_counts(_B)
    # combos sharing a card with h = row(a) U row(b); their intersection is h itself
    lower = lower_all - la - lb
    equal = equal_all - (ea + eb - 1)
    n_opp = valid.sum() - (na + nb - 1)
    eq = (lower + 0.5 * equal) / np.maximum(n_opp, 1)
    return np.where(valid, eq, np.nan)


def _runout_average(board, runouts) -> np.ndarray:
    """Average river equity over full-board completions; a combo only counts the completions
    that do not use its cards."""
    total = np.zeros(NUM_COMBOS)
    count = np.zeros(NUM_COMBOS)
    for extra in runouts:
        eq = river_equity_all(list(board) + list(extra))
        ok = ~np.isnan(eq)
        total[ok] += eq[ok]
        count[ok] += 1
    out = np.full(NUM_COMBOS, np.nan)
    good = (count > 0) & ~blocked_mask(board)
    out[good] = total[good] / count[good]
    return out


def _board_seed(board) -> int:
    seed = 0
    for c in sorted(int(x) for x in board):
        seed = seed * 53 + c + 1
    return seed


def turn_equity_all(board4) -> np.ndarray:
    rest = [c for c in range(52) if c not in set(board4)]
    return _runout_average(board4, [(r,) for r in rest])


def flop_equity_all(board3, n_runouts: int = FLOP_RUNOUTS) -> np.ndarray:
    rng = np.random.default_rng(_board_seed(board3))
    rest = np.array([c for c in range(52) if c not in set(board3)])
    runouts = [tuple(rng.choice(rest, size=2, replace=False)) for _ in range(n_runouts)]
    return _runout_average(board3, runouts)


@lru_cache(maxsize=1)
def _preflop_equity() -> np.ndarray:
    return np.load(PREFLOP_FILE)


def set_num_buckets(n: int) -> None:
    global NUM_BUCKETS
    n = int(n)
    if n < 2:
        raise ValueError("need at least 2 buckets")
    NUM_BUCKETS = n


def num_buckets() -> int:
    return NUM_BUCKETS


def bucket_names(n: int = None):
    n = NUM_BUCKETS if n is None else n
    return BUCKET_NAMES if n == 5 else tuple(f"B{i + 1}" for i in range(n))


def bucket_quantile_ranges(n: int = None) -> np.ndarray:
    """[n, 2] strength-quantile range (low, high) covered by each bucket."""
    n = NUM_BUCKETS if n is None else n
    edges = np.arange(n + 1) / n
    return np.stack([edges[:-1], edges[1:]], axis=1)


@lru_cache(maxsize=1)
def _quantile_grid():
    with open(CUTOFF_FILE) as f:
        data = json.load(f)
    return np.array(data["quantile_grid"])           # [4 streets, 1001]


@lru_cache(maxsize=16)
def _cutoffs(n: int):
    grid = _quantile_grid()
    qs = np.arange(1, n) / n
    xs = np.linspace(0, 1, grid.shape[1])
    return [np.interp(qs, xs, grid[s]) for s in range(grid.shape[0])]


def equity_all(board) -> np.ndarray:
    board = tuple(int(c) for c in board)
    n = len(board)
    if n == 0:
        return _preflop_equity().copy()
    if n == 3:
        return flop_equity_all(board)
    if n == 4:
        return turn_equity_all(board)
    if n == 5:
        return river_equity_all(board)
    raise ValueError("board must have 0, 3, 4 or 5 cards")


_STREET_OF_LEN = {0: 0, 3: 1, 4: 2, 5: 3}


def to_buckets(equity, street: int, n: int = None) -> np.ndarray:
    """Map equities to bucket ids 0..n-1 (-1 for NaN / blocked)."""
    cut = _cutoffs(NUM_BUCKETS if n is None else n)[street]
    b = np.searchsorted(cut, np.nan_to_num(equity, nan=-1.0), side="right")
    return np.where(np.isnan(equity), -1, b).astype(np.int64)


@lru_cache(maxsize=4096)
def _equity_cached(board_key) -> np.ndarray:
    out = equity_all(board_key)
    out.setflags(write=False)
    return out


@lru_cache(maxsize=8192)
def _bucket_all_cached(board_key, n: int) -> np.ndarray:
    out = to_buckets(_equity_cached(board_key), _STREET_OF_LEN[len(board_key)], n)
    out.setflags(write=False)
    return out


def bucket_all(board, n: int = None) -> np.ndarray:
    """int[1326]: bucket (0..n-1) of every combo on this board (-1 if blocked). Cached.
    n defaults to the process-wide NUM_BUCKETS; models pass their own count."""
    return _bucket_all_cached(tuple(sorted(int(c) for c in board)), NUM_BUCKETS if n is None else int(n))


def bucket(hole, board, n: int = None) -> int:
    b = int(bucket_all(board, n)[combo_index(int(hole[0]), int(hole[1]))])
    if b < 0:
        raise ValueError("hole cards overlap the board")
    return b


# ---------------------------------------------------------------- one-time build
def build(seed: int = 2026, preflop_boards: int = 4000, flop_boards: int = 300,
          turn_boards: int = 300, river_boards: int = 2000, verbose: bool = True):
    os.makedirs(DATA_DIR, exist_ok=True)
    rng = np.random.default_rng(seed)

    def log(msg):
        if verbose:
            print(msg, flush=True)

    # Pre-flop equity: average exact river equity over random boards, then average inside
    # each of the 169 hand classes (suit-isomorphic hands have the same equity).
    t0 = time.perf_counter()
    total = np.zeros(NUM_COMBOS)
    count = np.zeros(NUM_COMBOS)
    for _ in range(preflop_boards):
        eq = river_equity_all(rng.choice(52, size=5, replace=False))
        ok = ~np.isnan(eq)
        total[ok] += eq[ok]
        count[ok] += 1
    raw = total / count
    r1, r2 = COMBOS[:, 0] >> 2, COMBOS[:, 1] >> 2
    suited = (COMBOS[:, 0] & 3) == (COMBOS[:, 1] & 3)
    cls = np.maximum(r1, r2) * 1000 + np.minimum(r1, r2) * 10 + suited
    pre = np.empty(NUM_COMBOS)
    for k in np.unique(cls):
        m = cls == k
        pre[m] = raw[m].mean()
    np.save(PREFLOP_FILE, pre)
    log(f"pre-flop equity table: {len(np.unique(cls))} classes, {time.perf_counter() - t0:.1f}s")

    grid_q = np.linspace(0, 1, 1001)
    grid = [np.quantile(pre, grid_q)]

    for street, n_cards, n_boards, fn in ((1, 3, flop_boards, flop_equity_all),
                                          (2, 4, turn_boards, turn_equity_all),
                                          (3, 5, river_boards, river_equity_all)):
        t0 = time.perf_counter()
        vals = []
        for _ in range(n_boards):
            eq = fn(tuple(int(c) for c in rng.choice(52, size=n_cards, replace=False)))
            vals.append(eq[~np.isnan(eq)])
        vals = np.concatenate(vals)
        grid.append(np.quantile(vals, grid_q))
        log(f"street {street}: {n_boards} boards, {len(vals):,} hands, {time.perf_counter() - t0:.1f}s")

    with open(CUTOFF_FILE, "w") as f:
        json.dump({"seed": seed, "flop_runouts": FLOP_RUNOUTS,
                   "quantile_grid": [[round(float(x), 6) for x in g] for g in grid]}, f)
    _quantile_grid.cache_clear()
    _cutoffs.cache_clear()
    _preflop_equity.cache_clear()
    _equity_cached.cache_clear()
    _bucket_all_cached.cache_clear()
    log("5-bucket cut-offs per street: " + json.dumps([[round(float(x), 3) for x in c] for c in _cutoffs(5)]))


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        build()
    else:
        print(__doc__)
