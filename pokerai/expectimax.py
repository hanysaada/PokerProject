"""Depth-limited Expectimax over the rest of the current betting round (V3 section 12.2).

Value of a node = change of our stack relative to the root decision:
  our node            max over our legal actions
  opponent node       sum_r P(r) * V(child_r)        (mode "expectimax")
                      min_r V(child_r)                (mode "minimax", worst-case baseline)
                      P(r) and the child's range come from the opponent model; the child range
                      is the branch-specific range b_r(h) ~ b(h) * P(r | bucket(h), situation)
  we fold             -(chips we put in since the root)
  opponent folds      pot - (chips we put in since the root)
  round closes        p_win * pot - (chips we put in since the root), where p_win is computed
                      against THIS branch's range (Monte Carlo; exact on the river)
Later betting rounds are not searched (V3 simplification).
"""

from dataclasses import dataclass, field, replace
from typing import Dict

import numpy as np

from . import engine
from .buckets import bucket_all
from .engine import ACTION_NAMES
from .montecarlo import equity

ACTION_ORDER = (engine.FOLD, engine.CALL, engine.RAISE)   # deterministic tie-break order


@dataclass
class SearchStats:
    leaves: int = 0
    opp_nodes: int = 0
    log: list = field(default_factory=list)


class Expectimax:
    def __init__(self, model, mode: str = "expectimax", mc_samples: int = 300, seed: int = 0,
                 depth: str = "round", chance_samples: int = 6):
        """depth (V3 E5): 'one_step' = no opponent reply is searched: after our action the opponent is
        assumed to call/check and the hand is valued by pot odds (equity vs the current range);
        'round' = rest of the current betting round (the design's default); 'next_street' = also
        searches the next street's betting round, averaging over `chance_samples` sampled cards."""
        if mode not in ("expectimax", "minimax"):
            raise ValueError(mode)
        if depth not in ("one_step", "round", "next_street"):
            raise ValueError(depth)
        self.model = model
        self.mode = mode
        self.mc_samples = mc_samples
        self.depth = depth
        self.chance_samples = chance_samples
        self.rng = np.random.default_rng(seed)

    def action_values(self, hole, pub, opp_range, stats: SearchStats = None) -> Dict[int, float]:
        """EV of each of our legal actions at `pub` (we are pub.to_act)."""
        me = pub.to_act
        stats = stats if stats is not None else SearchStats()
        self._buckets = bucket_all(pub.board, self.model.num_buckets)
        self._streets_left = 1 if self.depth == "next_street" else 0
        root_contrib = pub.contrib[me]
        if self.depth == "one_step":
            return {a: self._one_step(hole, pub, a, opp_range, me, root_contrib, stats)
                    for a in engine.legal_actions(pub)}
        return {a: self._after(hole, engine.apply_action(pub, a), opp_range, me, root_contrib, stats)
                for a in engine.legal_actions(pub)}

    def _one_step(self, hole, pub, action, opp_range, me, root_contrib, stats):
        """Pot-odds EV: fold = 0; otherwise assume the opponent calls/checks once (no fold equity,
        no re-raise) and value the pot with our equity against the current range."""
        if action == engine.FOLD:
            return 0.0
        nxt = engine.apply_action(pub, action)
        if not nxt.round_over and nxt.folded < 0:
            nxt = engine.apply_action(nxt, engine.CALL)
        spent = nxt.contrib[me] - root_contrib
        stats.leaves += 1
        p = equity(hole, nxt.board, opp_range.w, self.mc_samples, self.rng)
        return p * engine.pot(nxt) - spent

    def choose(self, hole, pub, opp_range, stats: SearchStats = None):
        values = self.action_values(hole, pub, opp_range, stats)
        best = max(ACTION_ORDER, key=lambda a: (values.get(a, -np.inf), -ACTION_ORDER.index(a)))
        return best, values

    # ---------------------------------------------------------------- recursion
    def _after(self, hole, pub, opp_range, me, root_contrib, stats):
        spent = pub.contrib[me] - root_contrib
        if pub.folded == me:
            return -float(spent)
        if pub.folded >= 0:
            return float(engine.pot(pub) - spent)
        if pub.round_over:
            if self._streets_left > 0 and pub.street < 3:
                return self._chance_node(hole, pub, opp_range, me, root_contrib, stats)
            stats.leaves += 1
            p = equity(hole, pub.board, opp_range.w, self.mc_samples, self.rng)
            return p * engine.pot(pub) - spent
        if pub.to_act == me:
            return max(self._after(hole, engine.apply_action(pub, a), opp_range, me, root_contrib, stats)
                       for a in engine.legal_actions(pub))
        return self._opponent_node(hole, pub, opp_range, me, root_contrib, stats)

    def _chance_node(self, hole, pub, opp_range, me, root_contrib, stats):
        """Average over sampled next-street cards, then search that street's betting round."""
        need = engine.BOARD_LEN[pub.street + 1] - len(pub.board)
        known = set(hole) | set(pub.board)
        deck = np.array([c for c in range(52) if c not in known])
        saved_buckets, saved_left = self._buckets, self._streets_left
        self._streets_left -= 1
        total = 0.0
        for _ in range(self.chance_samples):
            new = tuple(int(c) for c in self.rng.choice(deck, size=need, replace=False))
            board = pub.board + new
            nxt = replace(pub, street=pub.street + 1, board=board, to_act=1 - pub.button, raises=0,
                          acted=(False, False), round_over=False)
            self._buckets = bucket_all(board, self.model.num_buckets)
            total += self._after(hole, nxt, opp_range.remove_cards(new), me, root_contrib, stats)
        self._buckets, self._streets_left = saved_buckets, saved_left
        return total / self.chance_samples

    def _opponent_node(self, hole, pub, opp_range, me, root_contrib, stats):
        stats.opp_nodes += 1
        sit, cap = engine.situation(pub), engine.cap_reached(pub)
        legal = engine.legal_actions(pub)
        probs = opp_range.response_probs(self.model, sit, cap, self._buckets)
        values = {}
        for r in legal:
            child_range = opp_range.branch(self.model, sit, cap, r, self._buckets)
            values[r] = self._after(hole, engine.apply_action(pub, r), child_range, me, root_contrib, stats)
        if stats.log is not None and len(stats.log) < 50:
            stats.log.append((pub.raises, {ACTION_NAMES[r]: (round(float(probs[r]), 3), round(values[r], 2))
                                           for r in legal}))
        if self.mode == "minimax":
            return min(values.values())
        return float(sum(probs[r] * values[r] for r in legal))
