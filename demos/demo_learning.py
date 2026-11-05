"""Watch P_learned move toward the hidden P_true of one opponent.
Run: python3 -m demos.demo_learning [opponent] [hands]"""

import sys

import numpy as np

from pokerai import engine
from pokerai.agents import make_agent
from pokerai.buckets import BUCKET_NAMES
from pokerai.match import play_hand
from pokerai.models import load_p_default, total_variation
from pokerai.opponents import SimOpponent, p_true


def row(m, s, k):
    return "/".join(f"{100 * x:.0f}" for x in m.probs(s, k))


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "station"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    target, pd = p_true(name), load_p_default()
    agent = make_agent("adaptive", seed=1, mc_samples=100)
    opp = SimOpponent(target, seed=2)
    rng = np.random.default_rng(3)
    print(f"adaptive agent vs {name}; distance = visit-weighted total variation to P_true")
    print(f"P_true facing a bet (F/C/R %): " + "  ".join(f"{b}={row(target, 1, k)}" for k, b in enumerate(BUCKET_NAMES)))
    print(f"{'hands':>6s} {'obs':>6s} {'dist(P_learned)':>16s} {'dist(P_default)':>16s}   P_learned facing a bet (F/C/R %)")
    for i in range(n + 1):
        if i % 100 == 0:
            visits = agent.model.counts.sum(axis=-1) + 1e-9
            print(f"{i:6d} {agent.model.num_observations():6.0f} {total_variation(agent.model, target, visits):16.3f}"
                  f" {total_variation(pd, target, visits):16.3f}   "
                  + "  ".join(f"{b}={row(agent.model, 1, k)}" for k, b in enumerate(BUCKET_NAMES)))
        if i < n:
            play_hand(engine.make_deal(rng), i % 2, (agent, opp))
