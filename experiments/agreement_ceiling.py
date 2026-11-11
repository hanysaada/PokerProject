"""Decision-agreement ceiling (review finding M5; post-hoc diagnostic, does not change any result).

Decision agreement (V3 17.5) compares the evaluated agent's action with the reference agent's action in the same
situation, on the first `agreement_deals` test deals. The reference "shadow" uses its own Monte Carlo seed, so even a
perfect opponent model cannot agree 100%. This measures that ceiling directly: the reference agent (true model) is
evaluated with the reference agent as its shadow, on exactly the same deals and seeds as the core agreement numbers.

    python3 -m experiments.agreement_ceiling [--workers N]
"""

import argparse
import os
import time
from multiprocessing import Pool

from experiments import harness
from experiments.freeze import require_frozen
from pokerai.agents import make_agent
from pokerai.opponents import opponent_model

OUT = os.path.join(harness.ROOT, "results", "secondary", "agreement_ceiling")


def _run(args):
    cfg, opponent = args
    harness.apply_config(cfg)
    target = opponent_model(opponent)
    n = cfg.get("agreement_deals", 100)
    deals = harness.make_deals(cfg, "test", cfg["test_deals"], opponent)[:n]
    agent = make_agent("reference", mc_samples=cfg["mc_samples"], p_true_model=target)
    shadow = make_agent("reference", mc_samples=cfg["mc_samples"], p_true_model=target)
    t0 = time.time()
    _, agree = harness.evaluate(cfg, agent, target, deals, "test", shadow=shadow, shadow_deals=n)
    return opponent, {"agreement_reference_vs_reference": agree, "deals": n, "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    cfg = harness.load_config()
    require_frozen(cfg)
    with Pool(args.workers) as pool:
        res = dict(pool.map(_run, [(cfg, o) for o in cfg["opponents"]]))
    harness.save(os.path.join(OUT, "summary.json"), {"per_opponent": res, "note": __doc__}, cfg)
    for o, v in res.items():
        print(f"{o:8s} reference vs reference agreement {v['agreement_reference_vs_reference']:.3f}  ({v['seconds']}s)")


if __name__ == "__main__":
    main()
