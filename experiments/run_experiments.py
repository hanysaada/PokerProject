"""Run Experiments 1 and 2 (V3 section 17) in parallel.

    python3 -m experiments.run_experiments --dry-run      tiny sizes, results/dryrun/ (pipeline check)
    python3 -m experiments.run_experiments                full run with config/config.json (section 9)

Experiment 2 runs the learning schedule per (opponent, run). Experiment 1 reuses its last test
point as agent (c) and evaluates agents (a), (b), (d) once per opponent on the same deals.
"""

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from experiments import harness, plots
from pokerai.stats import bootstrap_diff_ci, bootstrap_mean_ci

DRY = {"learning_hands": 20, "test_point_step": 10, "test_deals": 8, "mc_samples": 100,
       "runs": {"station": 2, "nit": 1}, "opponents": ["station", "nit"],
       "bootstrap": {"resamples": 300, "confidence": 0.95}}


def _schedule(args):
    cfg, opponent, run = args
    deals = harness.make_deals(cfg, "test", cfg["test_deals"], opponent)
    return harness.learning_schedule(cfg, opponent, run, deals)


def _static(args):
    cfg, kind, opponent = args
    deals = harness.make_deals(cfg, "test", cfg["test_deals"], opponent)
    return opponent, kind, harness.static_agent_results(cfg, kind, opponent, deals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()
    cfg = harness.load_config()
    out_dir = os.path.join(harness.ROOT, "results", "dryrun" if args.dry_run else "final")
    if args.dry_run:
        cfg.update(DRY)
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()

    jobs = [(cfg, o, r) for o in cfg["opponents"] for r in range(cfg["runs"][o])]
    static = [(cfg, k, o) for o in cfg["opponents"] for k in ("minimax", "generic", "reference")]
    with Pool(args.workers) as pool:
        sched_async = pool.map_async(_schedule, jobs)
        static_res = pool.map(_static, static)
        schedules = sched_async.get()
    print(f"simulation done in {time.time() - t0:.0f}s", flush=True)

    flat = {o: {} for o in cfg["opponents"]}
    for o, k, chips in static_res:
        flat[o][k] = chips
    bs = cfg["bootstrap"]
    summary = {"exp1": {}, "exp2": {}, "config": cfg}
    for o in cfg["opponents"]:
        runs = [s for s in schedules if s.opponent == o]
        hands = runs[0].hands
        by_point = [np.array([r.chips[i] for r in runs]) for i in range(len(hands))]
        adaptive = by_point[-1]
        harness.save(os.path.join(out_dir, f"exp2_{o}.json"),
                     {"opponent": o, "hands": hands, "chips": [b.tolist() for b in by_point],
                      "model_distance": [r.model_distance for r in runs],
                      "learning_block_chips": [r.learning_block_chips for r in runs],
                      "static": {k: v.tolist() for k, v in flat[o].items()}}, cfg)
        plots.learning_curve(os.path.join(out_dir, f"learning_curve_{o}.png"), o, hands, by_point, flat[o],
                             cfg, " (DRY RUN - not results)" if args.dry_run else "")
        e1 = {k: bootstrap_mean_ci(v, bs["resamples"], bs["confidence"]) for k, v in flat[o].items()}
        e1["adaptive"] = bootstrap_mean_ci(adaptive, bs["resamples"], bs["confidence"])
        diffs = {f"adaptive-{k}": bootstrap_diff_ci(adaptive, flat[o][k], bs["resamples"], bs["confidence"])
                 for k in ("generic", "minimax")}
        learn = bootstrap_diff_ci(by_point[-1], by_point[0], bs["resamples"], bs["confidence"])
        summary["exp1"][o] = {"agents": e1, "differences": diffs,
                              "question_A": all(d[1] > 0 for d in diffs.values())}
        summary["exp2"][o] = {"gain_last_minus_first": learn, "question_B": learn[1] > 0,
                              "model_distance_mean": np.mean([r.model_distance for r in runs], axis=0).tolist()}
    plots.exp1_bars(os.path.join(out_dir, "exp1.png"), {o: summary["exp1"][o]["agents"] for o in cfg["opponents"]},
                    cfg["opponents"])
    harness.save(os.path.join(out_dir, "summary.json"), summary, cfg)
    print(json.dumps({o: {k: [round(x, 3) for x in v] for k, v in summary["exp1"][o]["agents"].items()}
                      for o in cfg["opponents"]}, indent=1))
    print(f"all done in {time.time() - t0:.0f}s -> {out_dir}")


if __name__ == "__main__":
    main()
