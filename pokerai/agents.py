"""The four agents (V3 section 17.2). They share all code and differ only in the opponent model
used for hand reading and reaction prediction, and in the operator at opponent nodes:

  minimax   : P_default for hand reading, MIN at opponent nodes (worst-case baseline)
  generic   : P_default, average at opponent nodes
  adaptive  : P_learned (starts as P_default), average; learns after each learning hand
  reference : P_true of the opponent, average (perfect-opponent-model reference, not a competitor)
"""

from typing import Optional

from . import engine
from .expectimax import Expectimax, SearchStats
from .hand_range import read_range
import numpy as np

from .models import LearnedModel, OpponentModel, equal_probability_model, load_p_default


class PokerAgent:
    def __init__(self, model: OpponentModel, mode: str = "expectimax", mc_samples: int = 300,
                 seed: int = 0, learner=None, name: str = "", depth: str = "round"):
        self.model = model
        self.search = Expectimax(model, mode, mc_samples, seed, depth=depth)
        self.learner = learner          # callable(model, record) or None
        self.learning = learner is not None
        self.name = name or mode
        self.last_values = None

    def act(self, view: engine.PlayerView) -> int:
        pub = view.pub
        opp_range = read_range(self.model, view.hole, pub, 1 - view.player)
        action, values = self.search.choose(view.hole, pub, opp_range, SearchStats(log=None))
        self.last_values = values
        return action

    def end_hand(self, record) -> None:
        if self.learning:
            self.learner(self.model, record)

    def frozen_copy(self, seed: int) -> "PokerAgent":
        """Copy for evaluation: same model state, never learns."""
        model = self.model.copy() if isinstance(self.model, LearnedModel) else self.model
        return PokerAgent(model, self.search.mode, self.search.mc_samples, seed, None, self.name + "(frozen)",
                          depth=self.search.depth)


def make_agent(kind: str, seed: int = 0, mc_samples: int = 300, alpha: float = 5.0,
               p_true_model: Optional[OpponentModel] = None, learner=None,
               num_buckets: int = None, depth: str = "round", prior: str = "p_default",
               counts=None) -> PokerAgent:
    """num_buckets = the agent's own bucket count (default: the process-wide setting).
    prior = starting model of the adaptive agent: 'p_default' (design) or 'equal' (V3 E6).
    counts = optional P_learned counts to start from (e.g. a model saved after 1000 hands)."""
    p_default = load_p_default(num_buckets=num_buckets)
    if kind == "minimax":
        return PokerAgent(p_default, "minimax", mc_samples, seed, name="minimax", depth=depth)
    if kind == "generic":
        return PokerAgent(p_default, "expectimax", mc_samples, seed, name="generic", depth=depth)
    if kind == "adaptive":
        if learner is None:
            from .learning import update as learner
        start = equal_probability_model(num_buckets) if prior == "equal" else p_default
        model = LearnedModel(start, alpha)
        if counts is not None:
            model.counts = np.array(counts, dtype=float)
            model._cache = None
        return PokerAgent(model, "expectimax", mc_samples, seed, learner, "adaptive", depth=depth)
    if kind == "reference":
        if p_true_model is None:
            raise ValueError("reference agent needs the opponent's P_true")
        return PokerAgent(p_true_model, "expectimax", mc_samples, seed, name="reference", depth=depth)
    raise ValueError(kind)
