"""Experiment machinery (V3 section 17): seeds, deals, seat-swapped evaluation, the learning
schedule, and result files. No experiment is run by importing this module.

Seeds come from three families that never overlap: LEARN (learning hands), DEV (tuning), TEST
(evaluation deals). Every evaluation deal fixes the cards AND the opponent's random seed, so
all agents face exactly the same situations.
"""

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from typing import List

import numpy as np

from pokerai import buckets, engine
from pokerai.agents import make_agent
from pokerai.match import play_hand
from pokerai.models import total_variation
from pokerai.opponents import SimOpponent, p_true

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_FILE = os.path.join(ROOT, "config", "config.json")
FAMILY = {"learn": 1, "dev": 2, "test": 3}


def load_config(path: str = CONFIG_FILE) -> dict:
    with open(path) as f:
        cfg = json.load(f)
    apply_config(cfg)
    return cfg


def apply_config(cfg: dict) -> None:
    """Process-wide settings. Call in every worker process (spawned workers start fresh)."""
    buckets.set_num_buckets(cfg.get("num_buckets", 5))


def config_hash(cfg: dict) -> str:
    files = [json.dumps(cfg, sort_keys=True).encode()]
    for name in ("p_default.json", "p_true_styles.json"):
        with open(os.path.join(ROOT, "config", name), "rb") as f:
            files.append(f.read())
    with open(os.path.join(ROOT, "data", "bucket_cutoffs.json"), "rb") as f:
        files.append(f.read())
    return hashlib.sha256(b"".join(files)).hexdigest()[:12]


def seed(cfg: dict, family: str, *ids) -> int:
    ss = np.random.SeedSequence([cfg["seed_root"], FAMILY[family]] + [_int(i) for i in ids])
    return int(ss.generate_state(1)[0])


def _int(x):
    if isinstance(x, (int, np.integer)):
        return int(x)
    return int(hashlib.sha256(str(x).encode()).hexdigest()[:8], 16)


def make_deals(cfg: dict, family: str, n: int, *ids) -> List[engine.Deal]:
    rng = np.random.default_rng(seed(cfg, family, "deals", *ids))
    return [engine.make_deal(rng) for _ in range(n)]


def swap_holes(deal: engine.Deal) -> engine.Deal:
    return engine.Deal(holes=(deal.holes[1], deal.holes[0]), board=deal.board)


def evaluate(cfg: dict, agent, opp_model, deals, family: str = "test", tag="eval") -> np.ndarray:
    """Chips per hand for each deal (mean of the two seat-swapped games). The agent must not
    learn here. The opponent and the agent's Monte Carlo are re-seeded from the deal index, so
    every agent and every test point uses the same random numbers (common random numbers)."""
    if agent.learning:
        raise ValueError("evaluate() needs a frozen agent")
    out = np.empty(len(deals))
    for i, deal in enumerate(deals):
        total = 0
        for game, (d, button) in enumerate(((deal, 0), (swap_holes(deal), 1))):
            agent.search.rng = np.random.default_rng(seed(cfg, family, tag, "agent-mc", i, game))
            opp = SimOpponent(opp_model, seed(cfg, family, "opp", i, game))
            total += play_hand(d, button, (agent, opp), notify=False).payoffs[0]
        out[i] = total / 2.0
    return out


@dataclass
class ScheduleResult:
    opponent: str
    run: int
    hands: List[int] = field(default_factory=list)          # test points
    chips: List[List[float]] = field(default_factory=list)  # per test point: chips/hand per deal
    model_distance: List[float] = field(default_factory=list)
    learning_block_chips: List[float] = field(default_factory=list)   # mean chips/hand per block
    counts: list = None                                      # final P_learned counts


def learning_schedule(cfg: dict, opponent: str, run: int, test_deals, total: int = None,
                      step: int = None, family_eval: str = "test", opp_model=None,
                      test_points=None, agent_buckets: int = None) -> ScheduleResult:
    """Experiment 2 for one run: test a frozen copy at each test point (number of learning hands
    observed), default 0, step, ..., total. `agent_buckets` = the agent's own bucket count
    (Experiment 3); the opponent always uses `opp_model` / its P_true."""
    apply_config(cfg)
    total = cfg["learning_hands"] if total is None else total
    step = cfg["test_point_step"] if step is None else step
    points = sorted(set(test_points)) if test_points is not None else list(range(0, total + 1, step))
    total = points[-1]
    target = opp_model or p_true(opponent)
    learner_mode = cfg.get("learning_mode", "hard_and_soft")
    from pokerai import learning
    agent = make_agent("adaptive", seed=seed(cfg, "learn", opponent, run, "agent"),
                       mc_samples=cfg["mc_samples"], alpha=cfg["alpha"], num_buckets=agent_buckets,
                       learner=lambda m, rec: learning.update(m, rec, learner_mode))
    opp = SimOpponent(target, seed(cfg, "learn", opponent, run, "opp"))
    learn_deals = make_deals(cfg, "learn", total, opponent, run)
    same_shape = agent.model.table().shape == target.table().shape
    res = ScheduleResult(opponent, run)
    played = 0
    for point in points:
        block = 0
        for i in range(played, point):
            block += play_hand(learn_deals[i], i % 2, (agent, opp)).payoffs[0]
        if point > played:
            res.learning_block_chips.append(block / (point - played))
        played = point
        frozen = agent.frozen_copy(seed=0)
        res.hands.append(played)
        res.chips.append(evaluate(cfg, frozen, target, test_deals, family_eval).tolist())
        if same_shape:
            visits = agent.model.counts.sum(axis=-1)
            res.model_distance.append(total_variation(agent.model, target, visits if visits.sum() > 0 else None))
        else:
            res.model_distance.append(float("nan"))
    res.counts = agent.model.counts.tolist()
    return res


def static_agent_results(cfg: dict, kind: str, opponent: str, test_deals, family_eval: str = "test",
                         opp_model=None, agent_buckets: int = None) -> np.ndarray:
    """Experiment 1 rows (a), (b), (d): agents that do not learn."""
    apply_config(cfg)
    target = opp_model or p_true(opponent)
    agent = make_agent(kind, seed=0, mc_samples=cfg["mc_samples"], alpha=cfg["alpha"],
                       p_true_model=target if kind == "reference" else None, num_buckets=agent_buckets)
    return evaluate(cfg, agent, target, test_deals, family_eval)


def save(path: str, obj: dict, cfg: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    obj = dict(obj, config_hash=config_hash(cfg), saved_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(path, "w") as f:
        json.dump(obj, f)
