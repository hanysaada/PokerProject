"""Equity of our hand against a weighted opponent range (V3 section 12.1).

Before the river: Monte Carlo - sample an opponent combo from the range, deal the rest of
the board at random, compare hands; ties count 1/2. On the river nothing is left to deal,
so the equity is computed exactly over the whole range.
"""

import numpy as np

from .cards import COMBOS, NUM_COMBOS
from .evaluator import eval_hands


def exact_river_equity(hero, board, w) -> float:
    board = np.asarray(board, dtype=np.int64)
    me = eval_hands(np.concatenate([np.asarray(hero, dtype=np.int64), board]))
    live = np.nonzero(w > 0)[0]
    opp = eval_hands(np.concatenate([COMBOS[live], np.broadcast_to(board, (len(live), 5))], axis=1))
    wl = w[live]
    return float((wl * ((opp < me) + 0.5 * (opp == me))).sum() / wl.sum())


def equity(hero, board, w, n: int, rng: np.random.Generator) -> float:
    """P(win) + P(tie)/2 for `hero` vs a combo drawn from weights `w` (float[1326])."""
    board = [int(c) for c in board]
    if len(board) == 5:
        return exact_river_equity(hero, board, w)
    need = 5 - len(board)
    p = w / w.sum()
    opp_idx = rng.choice(NUM_COMBOS, size=n, p=p)
    opp = COMBOS[opp_idx]                                         # (n, 2)

    keys = rng.random((n, 52))
    known = np.array(list(hero) + board, dtype=np.int64)
    keys[:, known] = np.inf
    keys[np.arange(n), opp[:, 0]] = np.inf
    keys[np.arange(n), opp[:, 1]] = np.inf
    extra = np.argpartition(keys, need - 1, axis=1)[:, :need] if need < 52 else None

    full_board = np.concatenate([np.broadcast_to(np.array(board, dtype=np.int64), (n, len(board))), extra], axis=1)
    me = eval_hands(np.concatenate([np.broadcast_to(np.asarray(hero, dtype=np.int64), (n, 2)), full_board], axis=1))
    them = eval_hands(np.concatenate([opp, full_board], axis=1))
    return float(((me > them) + 0.5 * (me == them)).mean())
