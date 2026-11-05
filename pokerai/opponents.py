"""Simulated opponents with a hidden fixed strategy P_true (V3 section 9).

Facing a bet with bucket k:  Fold = 1 - c(k),  Call = c(k) (1 - r(k)),  Raise = c(k) r(k),
where c = stay-in chance (tight..loose) and r = raise-if-staying chance (passive..aggressive),
mixed by the style coordinates x = loose, y = aggressive in [0, 1]. Then the situation
adjustments of V3 9.4 and a 1% floor per legal action. P_true is only used here, by the
reference agent, and by measurement code - never by the learning agent.
"""

import json
import os

import numpy as np

from . import engine
from . import buckets
from .buckets import bucket
from .models import CONFIG_DIR, TableModel, bucket_midpoints, interp_buckets

TEST_TYPES = ("nit", "tag", "station", "lag")
DEV_TYPES = ("d1", "d2", "d3", "d4")
VW, W, M, S, VS = range(5)

# V3's adjustment rules name buckets; for other bucket counts they apply by strength quantile:
# weak = VW and W (midpoint < 0.4), medium/strong = M and S (0.4 - 0.8), very strong = VS (>= 0.8).
WEAK_BELOW, VS_FROM = 0.4, 0.8


def load_styles(path: str = None) -> dict:
    with open(path or os.path.join(CONFIG_DIR, "p_true_styles.json")) as f:
        return json.load(f)


def _floor(row: np.ndarray, legal: np.ndarray, min_prob: float) -> np.ndarray:
    row = np.where(legal, np.maximum(row, min_prob), 0.0)
    return row / row.sum()


def build_p_true(loose: float, aggressive: float, styles: dict = None, name: str = "",
                 num_buckets: int = None) -> TableModel:
    st = styles or load_styles()
    n = buckets.num_buckets() if num_buckets is None else num_buckets
    x, y = float(loose), float(aggressive)
    c = (1 - x) * np.array(st["stay_in"]["tight"]) + x * np.array(st["stay_in"]["loose"])
    r = (1 - y) * np.array(st["raise_if_staying"]["passive"]) + y * np.array(st["raise_if_staying"]["aggressive"])
    bet = ((1 - y) * np.array(st["bet_when_nobody_bet"]["passive"])
           + y * np.array(st["bet_when_nobody_bet"]["aggressive"]))
    # tight players bluff less: betting chance of VW and W scaled by the factor (blended by x)
    bluff = (1 - x) * st["tight_bluff_factor"] + x * 1.0
    bet[[VW, W]] *= bluff
    c, r, bet = (interp_buckets(v, n) for v in (c, r, bet))
    mid = bucket_midpoints(n)
    weak = mid < WEAK_BELOW
    med_strong = (mid >= WEAK_BELOW) & (mid < VS_FROM)

    t = np.zeros((engine.NUM_SITUATIONS, n, 3))
    mp = st["min_prob"]
    for k in range(n):
        t[0, k] = _floor(np.array([0.0, 1 - bet[k], bet[k]]), np.array([False, True, True]), mp)
        base = np.array([1 - c[k], c[k] * (1 - r[k]), c[k] * r[k]])
        for s in range(1, engine.NUM_SITUATIONS):
            earlier_raise = (s - 1) // 2 == 1
            river = (s - 1) % 2 == 1
            row = base.copy()
            if earlier_raise:
                if weak[k]:
                    f = st["reraise_weak_factor"]
                    moved = row[1] * (1 - f) + row[2] * (1 - f)
                    row[1] *= f
                    row[2] *= f
                    row[0] += moved
                elif med_strong[k]:
                    f = st["reraise_medium_strong_raise_factor"]
                    moved = row[2] * (1 - f)
                    row[2] *= f
                    row[1] += moved
            if river and weak[k]:
                f = st["river_weak_call_factor"]
                moved = row[1] * (1 - f)
                row[1] *= f
                row[0] += moved
            t[s, k] = _floor(row, np.array([True, True, True]), mp)
    return TableModel(t, name or f"P_true(loose={x}, aggressive={y})")


def p_true(type_name: str, styles: dict = None, num_buckets: int = None) -> TableModel:
    st = styles or load_styles()
    spec = st["types"].get(type_name) or st["dev_types"][type_name]
    return build_p_true(spec["loose"], spec["aggressive"], st, name=type_name, num_buckets=num_buckets)


def opponent_model(name: str, num_buckets: int = None):
    """Fixed opponent strategies by name: test/dev types, or 'p_default' (V3 E7 sanity check)."""
    if name == "p_default":
        from .models import load_p_default
        return load_p_default(num_buckets=num_buckets)
    return p_true(name, num_buckets=num_buckets)


class OpponentSpec:
    """Which strategy the opponent uses at learning hand i (and at a test point after i hands).
    'nit'                -> always nit
    'switch:nit:lag:100' -> nit for the first 100 hands, then lag (V3 E8)"""

    def __init__(self, spec: str, num_buckets: int = None):
        self.spec = spec
        parts = spec.split(":")
        if parts[0] == "switch":
            self.before = opponent_model(parts[1], num_buckets)
            self.after = opponent_model(parts[2], num_buckets)
            self.switch_at = int(parts[3])
        else:
            self.before = self.after = opponent_model(spec, num_buckets)
            self.switch_at = 10 ** 12

    def model_at(self, hands_played: int):
        return self.before if hands_played < self.switch_at else self.after


class SimOpponent:
    """Plays from a fixed table. Looks only at its own PlayerView. Never adapts."""

    def __init__(self, model, seed: int):
        self.model = model
        self.rng = np.random.default_rng(seed)

    def act(self, view: engine.PlayerView) -> int:
        pub = view.pub
        k = bucket(view.hole, pub.board, self.model.num_buckets)
        p = self.model.probs(engine.situation(pub), k, engine.cap_reached(pub))
        a = int(self.rng.choice(3, p=p))
        assert a in engine.legal_actions(pub)
        return a

    def end_hand(self, record) -> None:
        pass
