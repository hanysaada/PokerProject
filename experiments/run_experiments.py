"""Step D: Experiments 1 and 2 (V3 section 17) on the test opponents, with the frozen config.

    python3 -m experiments.run_experiments --dry-run      tiny sizes -> results/dryrun/
    python3 -m experiments.run_experiments                frozen config -> results/final/

Experiment 2 = learning schedule per (opponent, run) at 0, 100, ..., 1000 hands. Experiment 1 uses
its last test point as agent (c) and evaluates agents (a), (b), (d) on the same deals.
Raw per-job results are kept in <out>/raw/ (resumable); summary.json and figures are rebuilt from them.
"""

import argparse
import json
import os
import time

import numpy as np

from experiments import harness, jobs, plots
from experiments.freeze import require_frozen
from pokerai.stats import bootstrap_diff_ci, bootstrap_mean_ci

DRY = {"learning_hands": 20, "test_point_step": 10, "test_deals": 4, "mc_samples": 50, "agreement_deals": 2,
       "runs": {"station": 2, "nit": 1}, "opponents": ["station", "nit"],
       "bootstrap": {"resamples": 300, "confidence": 0.95}}

STATIC = ("minimax", "generic", "reference")


def build_jobs(cfg, tag=""):
    js = []
    for o in cfg["opponents"]:
        deals = ["test", cfg["test_deals"], o]
        for r in range(cfg["runs"][o]):
            js.append({"id": f"{tag}sched_{o}_run{r}", "kind": "schedule", "cfg": cfg, "opponent": o, "run": r,
                       "deals": deals, "agreement_deals": cfg.get("agreement_deals", 0)})
        for k in STATIC:
            js.append({"id": f"{tag}static_{k}_{o}", "kind": "static", "cfg": cfg, "opponent": o, "agent": k,
                       "deals": deals})
    return js


def summarize(cfg, res, out_dir, tag="", title_note=""):
    bs = cfg["bootstrap"]
    summary = {"exp1": {}, "exp2": {}}
    for o in cfg["opponents"]:
        ids = [f"{tag}sched_{o}_run{r}" for r in range(cfg["runs"][o])]
        chips = jobs.stack_runs(res, ids)                         # [runs, points, deals]
        hands = res[ids[0]]["hands"]
        by_point = [chips[:, i, :] for i in range(len(hands))]
        flat = {k: np.array(res[f"{tag}static_{k}_{o}"]["chips"]) for k in STATIC}
        plots.learning_curve(os.path.join(out_dir, f"learning_curve_{o}.png"), o, hands, by_point, flat, cfg,
                             title_note)
        curve = [bootstrap_mean_ci(b, bs["resamples"], bs["confidence"], seed=i) for i, b in enumerate(by_point)]
        gain = bootstrap_diff_ci(by_point[-1], by_point[0], bs["resamples"], bs["confidence"])
        agents = {k: bootstrap_mean_ci(v, bs["resamples"], bs["confidence"]) for k, v in flat.items()}
        agents["adaptive"] = curve[-1]
        diffs = {f"adaptive-{k}": bootstrap_diff_ci(by_point[-1], flat[k], bs["resamples"], bs["confidence"])
                 for k in ("generic", "minimax", "reference")}
        dist = np.nanmean([res[i]["model_distance"] for i in ids], axis=0).tolist()
        agree = (np.mean([res[i]["agreement"] for i in ids], axis=0).tolist()
                 if res[ids[0]].get("agreement") else [])
        ref_minus_gen = bootstrap_diff_ci(flat["reference"], flat["generic"], bs["resamples"], bs["confidence"])
        share = ((agents["adaptive"][0] - agents["generic"][0]) / ref_minus_gen[0]
                 if ref_minus_gen[1] > 0 else None)          # V3 17.5: only if the denominator is clearly > 0
        summary["exp2"][o] = {"hands": hands, "curve_mean_low_high": curve, "gain_1000_minus_0": gain,
                              "question_B_yes": bool(gain[1] > 0), "model_distance_mean": dist,
                              "decision_agreement_with_reference_mean": agree,
                              "share_of_possible_improvement": share, "reference_minus_generic": ref_minus_gen,
                              "type_identification": type_identification([res[i] for i in ids], o),
                              "learning_block_chips_mean": np.mean([res[i]["learning_block_chips"] for i in ids],
                                                                   axis=0).tolist(),
                              "runs": len(ids)}
        summary["exp1"][o] = {"agents_mean_low_high": agents, "differences": diffs,
                              "question_A_yes": bool(diffs["adaptive-generic"][1] > 0 and
                                                     diffs["adaptive-minimax"][1] > 0)}
    plots.exp1_bars(os.path.join(out_dir, "exp1.png"),
                    {o: summary["exp1"][o]["agents_mean_low_high"] for o in cfg["opponents"]}, cfg["opponents"])
    harness.save(os.path.join(out_dir, "summary.json"), dict(summary, config=cfg), cfg)
    return summary


EXPECTED_BOX = {"nit": "tight-passive", "tag": "tight-aggressive", "station": "loose-passive",
                "lag": "loose-aggressive"}


def type_identification(runs, opponent):
    """V3 E3: learning hands until the VPIP/AF label is correct and stays correct, per run (None = never)."""
    if opponent not in EXPECTED_BOX or not runs or not runs[0].get("type_labels"):
        return None
    out = []
    for r in runs:
        labels = r["type_labels"]
        settled = None
        for k in range(len(labels) - 1, -1, -1):
            if labels[k][1] != EXPECTED_BOX[opponent]:
                break
            settled = labels[k][0]
        out.append(settled)
    final_ok = [r["type_labels"][-1][1] == EXPECTED_BOX[opponent] for r in runs]
    return {"hands_until_correct_per_run": out, "correct_at_end_fraction": float(np.mean(final_ok)),
            "final_labels": [r["type_labels"][-1][1] for r in runs], "expected": EXPECTED_BOX[opponent]}


def print_summary(summary):
    for o, e in summary["exp1"].items():
        a = e["agents_mean_low_high"]
        row = "  ".join(f"{k} {a[k][0]:+.2f} [{a[k][1]:+.2f},{a[k][2]:+.2f}]"
                        for k in ("minimax", "generic", "adaptive", "reference"))
        g = summary["exp2"][o]["gain_1000_minus_0"]
        print(f"{o:8s} {row}\n         Q_A={e['question_A_yes']}  learning gain {g[0]:+.2f} [{g[1]:+.2f},{g[2]:+.2f}]"
              f"  Q_B={summary['exp2'][o]['question_B_yes']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    cfg = harness.load_config()
    if args.dry_run:
        cfg.update(DRY)
        out_dir = os.path.join(harness.ROOT, "results", "dryrun")
    else:
        require_frozen(cfg)
        out_dir = os.path.join(harness.ROOT, "results", "final")
    t0 = time.time()
    res = jobs.run_jobs(build_jobs(cfg), out_dir, args.workers, fresh=args.dry_run, name="core_exp1_exp2")
    summary = summarize(cfg, res, out_dir, title_note=" (DRY RUN - not results)" if args.dry_run else "")
    print_summary(summary)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out_dir}")


if __name__ == "__main__":
    main()
