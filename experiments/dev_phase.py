"""Phase 1 - development (PROJECT_PLAN.md section 15). Uses ONLY development opponents D1-D4, a P_default
player and development seeds; the test opponents' learning/evaluation data are never touched.

    order: mc -> precheck -> evalsize -> alpha
    python3 -m experiments.dev_phase mc         MC samples from {200, 500, 1000} (rule below)
    python3 -m experiments.dev_phase precheck   V3 9.4: each test type, 10,000 hands vs the generic agent
    python3 -m experiments.dev_phase evalsize   CI half-width for 250 / 500 / 1000 evaluation deals
    python3 -m experiments.dev_phase alpha      alpha from {1, 5, 10, 20} (V3 16 rule) at the chosen MC
    add --dry-run for tiny sizes (results/dryrun_dev/)

Note on the pre-check: it measures only the opponents' own numbers (VPIP, AF), never how well our agent
does, so it cannot bias the results (V3 9.4). The test types play against the generic agent here, which
is not the learning data of any experiment.

Rules fixed before running:
  MC     smallest count in {200, 500, 1000} whose decisions agree with 3000-sample decisions in >= 95%
         of 300 dev spots; if none qualifies, the largest. Time per decision is recorded.
  alpha  V3 16: learning schedule vs D1-D4, 3 runs each, test points 100/300/1000, dev deals; highest
         mean chips/hand over test points and opponents; if a LARGER alpha is within the noise (paired
         bootstrap 95% CI of best - larger contains 0), pick the larger one (the largest such).
  eval   500 deals x 2 seats = V3's 1,000 test hands; the CI half-widths are reported, not used to tune.
"""

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from experiments import harness, jobs
from pokerai import engine
from pokerai.agents import make_agent
from pokerai.hand_range import read_range
from pokerai.match import play_hand
from pokerai.opponents import DEV_TYPES, TEST_TYPES, SimOpponent, p_true
from pokerai.playerstats import PlayerStats
from pokerai.stats import bootstrap_diff_ci, bootstrap_mean_ci

DEV_DIR = os.path.join(harness.ROOT, "results", "dev")
ALPHAS = [1, 5, 10, 20]
MC_CANDIDATES = [200, 500, 1000]
MC_REFERENCE = 3000
MC_SPOTS = 300
MC_AGREEMENT = 0.95
EVAL_SIZES = [250, 500, 1000]
EVAL_DEALS = 500


def out_dir(dry):
    return os.path.join(harness.ROOT, "results", "dryrun_dev") if dry else DEV_DIR


def write(path, obj, cfg):
    harness.save(path, obj, cfg)
    print(json.dumps({k: v for k, v in obj.items() if k not in ("rules",)}, indent=1, default=str))


# ---------------------------------------------------------------- pre-check (V3 9.4)
def precheck(cfg, dry, workers):
    hands, chunks = (20, 2) if dry else (1000, 10)
    names = ("p_default",) + TEST_TYPES
    c_mc = dict(cfg, mc_samples=_chosen_mc(dry, cfg))
    js = [{"id": f"stats_{n}_chunk{c}", "kind": "stats", "cfg": c_mc, "opponent": n, "chunk": c, "hands": hands}
          for n in names for c in range(chunks)]
    d = os.path.join(out_dir(dry), "precheck")
    res = jobs.run_jobs(js, d, workers, fresh=dry, name="dev_precheck")
    total = {}
    for n in names:
        st = PlayerStats()
        for c in range(chunks):
            for k, v in res[f"stats_{n}_chunk{c}"]["stats"].items():
                setattr(st, k, getattr(st, k) + v)
        total[n] = st
    base = total["p_default"]
    lines = {"vpip": base.vpip, "af": base.af, "fold_to_bet": base.fold_to_bet,
             "measured": f"P_default player, {base.hands} hands vs the generic agent (V3 section 6)"}
    expect = {"nit": "tight-passive", "tag": "tight-aggressive", "station": "loose-passive", "lag": "loose-aggressive"}
    table = {}
    for n in names:
        st = total[n]
        row = {"hands": st.hands, "vpip": st.vpip, "pfr": st.pfr, "af": st.af, "fold_to_bet": st.fold_to_bet,
               "wtsd": st.wtsd}
        if n != "p_default":
            row["box_by_vpip_af"] = harness.type_label(st, lines)
            row["box_by_foldtobet_af"] = (("loose" if st.fold_to_bet < base.fold_to_bet else "tight") + "-" +
                                          ("aggressive" if st.af > base.af else "passive"))
            row["expected"] = expect[n]
            row["ok_vpip_af"] = row["box_by_vpip_af"] == expect[n]
        table[n] = row
    if not dry:
        with open(os.path.join(harness.ROOT, "data", "type_lines.json"), "w") as f:
            json.dump(lines, f, indent=1)
    write(os.path.join(out_dir(dry), "precheck.json"), {"dividing_lines": lines, "types": table}, cfg)


# ---------------------------------------------------------------- MC samples
class _Recorder:
    def __init__(self, agent):
        self.agent, self.spots = agent, []

    def act(self, view):
        self.spots.append(view)
        return self.agent.act(view)


def mc_spots(cfg, n_spots):
    spots = []
    rng = np.random.default_rng(harness.seed(cfg, "dev", "mc-spots"))
    for d in DEV_TYPES:
        opp = SimOpponent(p_true(d), harness.seed(cfg, "dev", "mc-opp", d))
        rec = _Recorder(make_agent("generic", seed=1, mc_samples=100))
        i = 0
        while len(rec.spots) < n_spots // len(DEV_TYPES):
            play_hand(engine.make_deal(rng), i % 2, (rec, opp), notify=False)
            i += 1
        spots += rec.spots[: n_spots // len(DEV_TYPES)]
    return spots


def _decide(args):
    cfg, spots, n, tag = args
    harness.apply_config(cfg)
    agent = make_agent("generic", seed=7, mc_samples=n)
    acts, t0 = [], time.perf_counter()
    for i, v in enumerate(spots):
        agent.search.rng = np.random.default_rng(harness.seed(cfg, "dev", "mc-eval", tag, n, i))
        a, _ = agent.search.choose(v.hole, v.pub, read_range(agent.model, v.hole, v.pub, 1 - v.player))
        acts.append(a)
    return (n, tag), acts, (time.perf_counter() - t0) / len(spots)


def mc(cfg, dry, workers):
    cands, ref, n_spots = ([50, 100], 300, 8) if dry else (MC_CANDIDATES, MC_REFERENCE, MC_SPOTS)
    spots = mc_spots(cfg, n_spots)
    with Pool(workers) as pool:
        out = pool.map(_decide, [(cfg, spots, n, "a") for n in cands + [ref]])
    acts = {k[0]: a for k, a, _ in out}
    secs = {k[0]: t for k, _, t in out}
    agree = {n: float(np.mean(np.array(acts[n]) == np.array(acts[ref]))) for n in cands}
    ok = [n for n in cands if agree[n] >= MC_AGREEMENT]
    chosen = min(ok) if ok else max(cands)
    write(os.path.join(out_dir(dry), "mc.json"),
          {"candidates": cands, "reference": ref, "spots": len(spots), "agreement_with_reference": agree,
           "seconds_per_decision": secs, "threshold": MC_AGREEMENT, "chosen": chosen,
           "rule": "smallest candidate with agreement >= threshold, else the largest"}, cfg)


# ---------------------------------------------------------------- evaluation size
def evalsize(cfg, dry, workers):
    sizes = [2, 4] if dry else EVAL_SIZES
    c = dict(cfg, mc_samples=_chosen_mc(dry, cfg))
    js = [{"id": f"generic_{d}", "kind": "static", "cfg": c, "opponent": d, "agent": "generic",
           "deals": ["dev", max(sizes), d]} for d in DEV_TYPES]
    res = jobs.run_jobs(js, os.path.join(out_dir(dry), "evalsize"), workers, fresh=dry, name="dev_evalsize")
    bs = cfg["bootstrap"]
    table = {}
    for d in DEV_TYPES:
        x = np.array(res[f"generic_{d}"]["chips"])
        table[d] = {}
        for n in sizes:
            m, lo, hi = bootstrap_mean_ci(x[:n], bs["resamples"], bs["confidence"])
            table[d][n] = {"mean": m, "half_width": (hi - lo) / 2, "sd_per_deal": float(x[:n].std(ddof=1))}
    write(os.path.join(out_dir(dry), "evalsize.json"),
          {"generic_agent_ci": table, "chosen_deals": EVAL_DEALS if not dry else 4,
           "note": "500 deals x 2 seats = V3's 1,000 test hands; widths are reported, not used to tune"}, cfg)


# ---------------------------------------------------------------- alpha
def _chosen_mc(dry, cfg):
    path = os.path.join(out_dir(dry), "mc.json")
    if not os.path.exists(path):
        raise SystemExit("run the mc step first")
    with open(path) as f:
        return json.load(f)["chosen"]


def alpha(cfg, dry, workers):
    alphas, points, runs, n_deals = ([1, 20], [5, 10], 1, 4) if dry else (ALPHAS, [100, 300, 1000], 3, EVAL_DEALS)
    base = dict(cfg, mc_samples=_chosen_mc(dry, cfg))
    js = []
    for a in alphas:
        c = dict(base, alpha=a)
        for d in DEV_TYPES:
            for r in range(runs):
                js.append({"id": f"alpha{a}_{d}_run{r}", "kind": "schedule", "cfg": c, "opponent": d, "run": r,
                           "deals": ["dev", n_deals, d], "test_points": points})
    res = jobs.run_jobs(js, os.path.join(out_dir(dry), "alpha"), workers, fresh=dry, name="dev_alpha")
    scores = {a: np.concatenate([np.mean(res[f"alpha{a}_{d}_run{r}"]["chips"], axis=0)
                                 for d in DEV_TYPES for r in range(runs)]) for a in alphas}
    means = {a: float(scores[a].mean()) for a in alphas}
    per_point = {a: np.mean([res[f"alpha{a}_{d}_run{r}"]["chips"] for d in DEV_TYPES for r in range(runs)],
                            axis=(0, 2)).tolist() for a in alphas}
    best = max(alphas, key=lambda a: means[a])
    bs = cfg["bootstrap"]
    chosen, diffs = best, {}
    for a in sorted(x for x in alphas if x > best):
        diffs[a] = bootstrap_diff_ci(scores[best], scores[a], bs["resamples"], bs["confidence"])
        if diffs[a][1] <= 0 <= diffs[a][2]:
            chosen = a
    write(os.path.join(out_dir(dry), "alpha.json"),
          {"alphas": alphas, "test_points": points, "runs": runs, "mc_samples": base["mc_samples"],
           "mean_chips": means, "mean_chips_per_point": per_point, "best": best,
           "diff_best_minus_larger": diffs, "chosen": chosen,
           "rule": "V3 16: highest mean; if a larger alpha is within the noise, the larger (largest such)"}, cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("precheck", "mc", "evalsize", "alpha"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    cfg = harness.load_config()
    if args.dry_run:
        cfg = dict(cfg, mc_samples=50, bootstrap={"resamples": 200, "confidence": 0.95})
    t0 = time.time()
    {"precheck": precheck, "mc": mc, "evalsize": evalsize, "alpha": alpha}[args.step](cfg, args.dry_run, args.workers)
    print(f"{args.step} done in {(time.time() - t0) / 60:.1f} min", file=sys.stderr)


if __name__ == "__main__":
    main()
