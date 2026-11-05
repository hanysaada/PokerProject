"""Step B (PROJECT_PLAN.md section 12): choose alpha and the Monte Carlo sample count on the
DEVELOPMENT opponents D1-D4 and development deals only. Test opponents and test deals are not used.

Rules (fixed before running):
  alpha: for each alpha in ALPHAS, learning runs vs D1-D4 evaluated at 100, 300 and 1000 hands.
         Score = mean chips/hand over test points, opponents and runs. Take the best alpha; if a
         LARGER alpha is within the noise (paired bootstrap CI of best - larger contains 0), take the
         largest such alpha (the more cautious one, V3 section 16).
  MC:    decisions of the generic agent in random spots vs D1-D4, computed with each candidate
         sample count and with 3000 samples. Take the smallest count whose decisions agree with the
         3000-sample decisions in at least MC_AGREEMENT of the spots.

    python3 -m experiments.tune [--dry-run]
"""

import argparse
import json
import os
import time

import numpy as np

from experiments import harness, jobs
from pokerai import engine
from pokerai.agents import make_agent
from pokerai.hand_range import read_range
from pokerai.match import play_hand
from pokerai.opponents import DEV_TYPES, SimOpponent, p_true
from pokerai.stats import bootstrap_diff_ci

ALPHAS = [1, 5, 10, 20]
POINTS = [100, 300, 1000]
RUNS = 3
DEV_DEALS = 250
MC_CANDIDATES = [200, 300, 500]
MC_REFERENCE = 3000
MC_SPOTS = 300
MC_AGREEMENT = 0.95


def mc_spots(cfg, n_spots):
    """Random decision spots for the generic agent, collected from play vs D1-D4 (dev seeds)."""
    spots = []
    rng = np.random.default_rng(harness.seed(cfg, "dev", "mc-spots"))
    for d in DEV_TYPES:
        opp = SimOpponent(p_true(d), harness.seed(cfg, "dev", "mc-opp", d))
        recorder = _Recorder(make_agent("generic", seed=1, mc_samples=100))
        while len(recorder.spots) < n_spots // len(DEV_TYPES):
            play_hand(engine.make_deal(rng), len(recorder.spots) % 2, (recorder, opp), notify=False)
        spots += recorder.spots[: n_spots // len(DEV_TYPES)]
    return spots


class _Recorder:
    def __init__(self, agent):
        self.agent, self.spots = agent, []

    def act(self, view):
        self.spots.append(view)
        return self.agent.act(view)


def _mc_job(args):
    cfg, spots, n = args
    harness.apply_config(cfg)
    agent = make_agent("generic", seed=7, mc_samples=n)
    out = []
    for i, v in enumerate(spots):
        agent.search.rng = np.random.default_rng(harness.seed(cfg, "dev", "mc-eval", n, i))
        rng_ = read_range(agent.model, v.hole, v.pub, 1 - v.player)
        a, _ = agent.search.choose(v.hole, v.pub, rng_)
        out.append(a)
    return n, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    cfg = harness.load_config()
    out_dir = os.path.join(harness.ROOT, "results", "dryrun_tuning" if args.dry_run else "tuning")
    alphas, points, runs, n_deals, spots_n = ALPHAS, POINTS, RUNS, DEV_DEALS, MC_SPOTS
    mc_cands, mc_ref = MC_CANDIDATES, MC_REFERENCE
    if args.dry_run:
        alphas, points, runs, n_deals, spots_n = [1, 20], [5, 10], 1, 4, 8
        mc_cands, mc_ref = [50, 100], 300
        cfg = dict(cfg, mc_samples=50)
    t0 = time.time()

    # ---- alpha
    job_list = []
    for a in alphas:
        c = dict(cfg, alpha=a)
        for d in DEV_TYPES:
            for r in range(runs):
                job_list.append({"id": f"alpha{a}_{d}_run{r}", "kind": "schedule", "cfg": c, "opponent": d,
                                 "run": r, "deals": ["dev", n_deals, d], "test_points": points})
    res = jobs.run_jobs(job_list, out_dir, args.workers, fresh=args.dry_run)
    # per alpha: [runs*opponents, deals] averaged over test points
    scores = {}
    for a in alphas:
        rows = [np.mean(res[f"alpha{a}_{d}_run{r}"]["chips"], axis=0) for d in DEV_TYPES for r in range(runs)]
        scores[a] = np.array(rows)          # [opp*runs, deals]; deals differ per opponent -> pair by row
    means = {a: float(scores[a].mean()) for a in alphas}
    best = max(alphas, key=lambda a: means[a])
    bs = cfg["bootstrap"]
    chosen, diffs = best, {}
    for a in sorted(x for x in alphas if x > best):
        d = bootstrap_diff_ci(scores[best].reshape(1, -1), scores[a].reshape(1, -1), bs["resamples"], bs["confidence"])
        diffs[a] = d
        if d[1] <= 0 <= d[2]:
            chosen = a

    # ---- Monte Carlo samples
    spots = mc_spots(cfg, spots_n)
    from multiprocessing import Pool
    with Pool(args.workers) as pool:
        decisions = dict(pool.map(_mc_job, [(cfg, spots, n) for n in mc_cands + [mc_ref]]))
    agreement = {n: float(np.mean(np.array(decisions[n]) == np.array(decisions[mc_ref]))) for n in mc_cands}
    ok = [n for n in mc_cands if agreement[n] >= MC_AGREEMENT]
    mc_chosen = min(ok) if ok else max(mc_cands)

    summary = {"alpha_mean_chips": means, "alpha_best": best, "alpha_diffs_vs_larger": diffs,
               "alpha_chosen": chosen, "mc_agreement_with_reference": agreement, "mc_reference": mc_ref,
               "mc_chosen": mc_chosen, "mc_spots": len(spots), "rules": __doc__,
               "seconds": round(time.time() - t0)}
    harness.save(os.path.join(out_dir, "tuning.json"), summary, cfg)
    print(json.dumps({k: v for k, v in summary.items() if k != "rules"}, indent=1))


if __name__ == "__main__":
    main()
