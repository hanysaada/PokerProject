"""Speed benchmark: seconds per hand for each agent vs a simulated opponent.
'cold' = new boards (bucket tables computed on the fly), 'warm' = same boards again (cached).
Run: python3 -m demos.bench_agents [hands] [mc_samples]"""

import sys
import time

import numpy as np

from pokerai import buckets, engine
from pokerai.agents import make_agent
from pokerai.match import play_hand
from pokerai.opponents import SimOpponent, p_true

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    mc = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    rng = np.random.default_rng(0)
    deals = [engine.make_deal(rng) for _ in range(n)]
    print(f"{n} hands, MC samples per leaf = {mc}")
    for kind in ("generic", "minimax", "adaptive", "reference"):
        buckets._bucket_all_cached.cache_clear()
        agent = make_agent(kind, seed=1, mc_samples=mc, p_true_model=p_true("station"))
        opp = SimOpponent(p_true("station"), seed=2)
        out = []
        for label in ("cold", "warm"):
            t0 = time.perf_counter()
            for i, d in enumerate(deals):
                play_hand(d, i % 2, (agent, opp))
            out.append(f"{label} {(time.perf_counter() - t0) / n:.3f} s/hand")
        print(f"  {kind:10s} " + "   ".join(out))
