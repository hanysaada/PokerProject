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
from pokerai.opponents import SimOpponent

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
    for name in ("bucket_cutoffs.json", "type_lines.json"):
        path = os.path.join(ROOT, "data", name)
        if os.path.exists(path):
            with open(path, "rb") as f:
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


class _Shadow:
    """Wraps the evaluated agent; at each of its decisions also asks `shadow` (e.g. the reference
    agent) what it would do in the same situation, without affecting play (V3 17.5 decision agreement)."""

    def __init__(self, agent, shadow):
        self.agent, self.shadow = agent, shadow
        self.same = 0
        self.total = 0

    def act(self, view):
        a = self.agent.act(view)
        self.same += int(self.shadow.act(view) == a)
        self.total += 1
        return a


def evaluate(cfg: dict, agent, opp_model, deals, family: str = "test", tag="eval", shadow=None,
             shadow_deals: int = 0):
    """Chips per hand for each deal (mean of the two seat-swapped games). The agent must not
    learn here. The opponent and the agent's Monte Carlo are re-seeded from the deal index, so
    every agent and every test point uses the same random numbers (common random numbers).
    With `shadow`, also returns the decision agreement on the first `shadow_deals` deals."""
    if agent.learning:
        raise ValueError("evaluate() needs a frozen agent")
    out = np.empty(len(deals))
    tee = _Shadow(agent, shadow) if shadow is not None else None
    for i, deal in enumerate(deals):
        total = 0
        player = tee if (tee is not None and i < shadow_deals) else agent
        for game, (d, button) in enumerate(((deal, 0), (swap_holes(deal), 1))):
            agent.search.rng = np.random.default_rng(seed(cfg, family, tag, "agent-mc", i, game))
            if tee is not None:
                shadow.search.rng = np.random.default_rng(seed(cfg, family, tag, "shadow-mc", i, game))
            opp = SimOpponent(opp_model, seed(cfg, family, "opp", i, game))
            total += play_hand(d, button, (player, opp), notify=False).payoffs[0]
        out[i] = total / 2.0
    if shadow is None:
        return out
    return out, (tee.same / tee.total if tee.total else float("nan"))


@dataclass
class ScheduleResult:
    opponent: str
    run: int
    hands: List[int] = field(default_factory=list)          # test points
    chips: List[List[float]] = field(default_factory=list)  # per test point: chips/hand per deal
    model_distance: List[float] = field(default_factory=list)
    agreement: List[float] = field(default_factory=list)    # decision agreement with the reference
    learning_block_chips: List[float] = field(default_factory=list)   # mean chips/hand per block
    type_labels: List[list] = field(default_factory=list)   # (hand, label) every 10 learning hands
    counts: list = None                                      # final P_learned counts
    cap_counts: list = None                                  # cap fold/call counts (cap-corrected variants)


def type_lines():
    """V3 section 6 dividing lines (VPIP, AF of a P_default player vs the generic agent), from the pre-check."""
    path = os.path.join(ROOT, "data", "type_lines.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def type_label(stats, lines) -> str:
    if stats.hands < 20 or lines is None:
        return "unknown"
    tl = "loose" if stats.vpip > lines["vpip"] else "tight"
    pa = "aggressive" if stats.af > lines["af"] else "passive"
    return f"{tl}-{pa}"


def learning_schedule(cfg: dict, opponent: str, run: int, test_deals, total: int = None,
                      step: int = None, family_eval: str = "test", opp_model=None,
                      test_points=None, agent_buckets: int = None, prior: str = "p_default",
                      decay: float = None, agreement_deals: int = 0) -> ScheduleResult:
    """Experiment 2 for one run: test a frozen copy at each test point (number of learning hands
    observed), default 0, step, ..., total.
      opponent        name ('station', 'p_default', 'switch:nit:lag:100', ...), see OpponentSpec
      agent_buckets   the agent's own bucket count (L1); the opponent keeps its own
      prior           'p_default' or 'equal' (E6);  decay: fading factor per hand (E8)
      agreement_deals decision agreement with the reference agent on the first k test deals"""
    from pokerai import learning
    from pokerai.opponents import OpponentSpec
    from pokerai.playerstats import PlayerStats
    apply_config(cfg)
    total = cfg["learning_hands"] if total is None else total
    step = cfg["test_point_step"] if step is None else step
    points = sorted(set(test_points)) if test_points is not None else list(range(0, total + 1, step))
    total = points[-1]
    spec = OpponentSpec(opponent) if opp_model is None else None
    model_at = (lambda i: opp_model) if opp_model is not None else spec.model_at
    learner_mode = cfg.get("learning_mode", "hard_and_soft")
    cap_counting = cfg.get("cap_counting", "v3")
    agent = make_agent("adaptive", seed=seed(cfg, "learn", opponent, run, "agent"),
                       mc_samples=cfg["mc_samples"], alpha=cfg["alpha"], num_buckets=agent_buckets, prior=prior,
                       learner=lambda m, rec: learning.update(m, rec, learner_mode, decay, cap_counting))
    opp_seed = seed(cfg, "learn", opponent, run, "opp")
    opp = SimOpponent(model_at(0), opp_seed)
    learn_deals = make_deals(cfg, "learn", total, opponent, run)
    lines = type_lines()
    stats = PlayerStats()
    res = ScheduleResult(opponent, run)
    played = 0
    for point in points:
        block = 0
        for i in range(played, point):
            opp.model = model_at(i)                     # switching opponents change here
            hand = play_hand(learn_deals[i], i % 2, (agent, opp))
            block += hand.payoffs[0]
            stats.add(hand, 1)
            if (i + 1) % 10 == 0:
                res.type_labels.append([i + 1, type_label(stats, lines)])
        if point > played:
            res.learning_block_chips.append(block / (point - played))
        played = point
        target = model_at(point)
        frozen = agent.frozen_copy(seed=0)
        res.hands.append(played)
        if agreement_deals > 0:
            ref = make_agent("reference", mc_samples=cfg["mc_samples"], p_true_model=target)
            chips, agree = evaluate(cfg, frozen, target, test_deals, family_eval, shadow=ref,
                                    shadow_deals=agreement_deals)
            res.agreement.append(agree)
        else:
            chips = evaluate(cfg, frozen, target, test_deals, family_eval)
        res.chips.append(chips.tolist())
        if agent.model.table().shape == target.table().shape:
            visits = agent.model.counts.sum(axis=-1)
            res.model_distance.append(total_variation(agent.model, target, visits if visits.sum() > 0 else None))
        else:
            res.model_distance.append(float("nan"))
    res.counts = agent.model.counts.tolist()
    res.cap_counts = agent.model.cap_counts.tolist()
    return res


def static_agent_results(cfg: dict, kind: str, opponent: str, test_deals, family_eval: str = "test",
                         opp_model=None, agent_buckets: int = None, depth: str = "round",
                         counts=None) -> np.ndarray:
    """Agents that do not learn: Experiment 1 rows (a), (b), (d); E5 depth variants; a frozen
    adaptive agent rebuilt from saved P_learned `counts`."""
    from pokerai.opponents import OpponentSpec
    apply_config(cfg)
    target = opp_model or OpponentSpec(opponent).model_at(10 ** 12)
    agent = make_agent(kind, seed=0, mc_samples=cfg["mc_samples"], alpha=cfg["alpha"],
                       p_true_model=target if kind == "reference" else None, num_buckets=agent_buckets,
                       depth=depth, counts=counts)
    if kind == "adaptive":
        agent = agent.frozen_copy(seed=0)
    return evaluate(cfg, agent, target, test_deals, family_eval)


def save(path: str, obj: dict, cfg: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    obj = dict(obj, config_hash=config_hash(cfg), saved_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(path, "w") as f:
        json.dump(obj, f)
