"""Step E - Experiment 3: how many buckets should the learning agent use? (lecturer's suggestion)

The opponent ALWAYS plays its true V3 strategy with 5 buckets, so it is identical for every B;
only the agent's bucket count B changes (its P_default is interpolated to B, PROJECT_PLAN decision 11).
For each B, opponent and run: adaptive learning curve at TEST_POINTS, plus the generic agent with B
buckets; the reference agent (true P_true, 5 buckets) is the same for every B. Runs use the same
learning seeds and evaluation deals for every B (paired comparison across B).

    python3 -m experiments.exp3_buckets [--dry-run]
"""

import argparse
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from experiments import harness, jobs  # noqa: E402
from experiments.freeze import require_frozen  # noqa: E402
from pokerai.stats import bootstrap_diff_ci, bootstrap_mean_ci  # noqa: E402

BUCKET_COUNTS = [2, 3, 4, 5, 6, 7, 8, 10]
TEST_POINTS = [0, 100, 300, 1000]
RUNS = 5


def build_jobs(cfg, counts, points, runs, opponents):
    js = []
    for o in opponents:
        deals = ["test", cfg["test_deals"], o]
        js.append({"id": f"static_reference_{o}", "kind": "static", "cfg": cfg, "opponent": o, "agent": "reference",
                   "deals": deals, "opp_buckets": 5})
        for b in counts:
            js.append({"id": f"static_generic_B{b}_{o}", "kind": "static", "cfg": cfg, "opponent": o,
                       "agent": "generic", "deals": deals, "agent_buckets": b, "opp_buckets": 5})
            for r in range(runs):
                js.append({"id": f"sched_B{b}_{o}_run{r}", "kind": "schedule", "cfg": cfg, "opponent": o, "run": r,
                           "deals": deals, "test_points": points, "agent_buckets": b, "opp_buckets": 5})
    return js


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    cfg = harness.load_config()
    counts, points, runs, opponents = BUCKET_COUNTS, TEST_POINTS, RUNS, cfg["opponents"]
    if args.dry_run:
        cfg.update({"test_deals": 4, "mc_samples": 50, "bootstrap": {"resamples": 300, "confidence": 0.95}})
        counts, points, runs, opponents = [3, 5], [0, 10], 2, ["station"]
        out_dir = os.path.join(harness.ROOT, "results", "dryrun_buckets")
    else:
        require_frozen(cfg)
        out_dir = os.path.join(harness.ROOT, "results", "buckets")
    t0 = time.time()
    res = jobs.run_jobs(build_jobs(cfg, counts, points, runs, opponents), out_dir, args.workers,
                        fresh=args.dry_run)
    bs = cfg["bootstrap"]

    summary = {"bucket_counts": counts, "test_points": points, "runs": runs, "per_opponent": {}}
    fig, axes = plt.subplots(1, len(opponents), figsize=(4.2 * len(opponents), 4), squeeze=False)
    for ax, o in zip(axes[0], opponents):
        final = {b: jobs.stack_runs(res, [f"sched_B{b}_{o}_run{r}" for r in range(runs)])[:, -1, :] for b in counts}
        generic = {b: np.array(res[f"static_generic_B{b}_{o}"]["chips"]) for b in counts}
        ref = np.array(res[f"static_reference_{o}"]["chips"])
        ad = {b: bootstrap_mean_ci(final[b], bs["resamples"], bs["confidence"], seed=b) for b in counts}
        ge = {b: bootstrap_mean_ci(generic[b], bs["resamples"], bs["confidence"], seed=b) for b in counts}
        best = max(counts, key=lambda b: ad[b][0])
        vs5 = {b: bootstrap_diff_ci(final[b], final[5], bs["resamples"], bs["confidence"]) for b in counts if b != 5} \
            if 5 in counts else {}
        summary["per_opponent"][o] = {"adaptive_final": ad, "generic": ge,
                                      "reference": bootstrap_mean_ci(ref, bs["resamples"], bs["confidence"]),
                                      "best_B": best, "diff_vs_B5": vs5}
        x = np.array(counts)
        ax.errorbar(x, [ad[b][0] for b in counts], yerr=[[ad[b][0] - ad[b][1] for b in counts],
                                                         [ad[b][2] - ad[b][0] for b in counts]],
                    fmt="o-", color="#1f3864", capsize=3, label=f"adaptive after {points[-1]} hands")
        ax.plot(x, [ge[b][0] for b in counts], "s:", color="#6b7280", label="generic (P_default, B buckets)")
        ax.axhline(ref.mean(), ls="--", color="#374151", lw=1, label="reference (true P_true)")
        ax.set_title(o)
        ax.set_xlabel("number of buckets used by the agent")
        ax.set_xticks(x)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("average chips won per hand")
    axes[0][0].legend(frameon=False, fontsize=7)
    note = " (DRY RUN - not results)" if args.dry_run else ""
    fig.suptitle("Experiment 3: number of buckets" + note)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "exp3_bucket_count.png"), dpi=150)
    plt.close(fig)

    # learning curves per B on the headline opponent
    o = cfg["headline_opponent"] if cfg["headline_opponent"] in opponents else opponents[0]
    fig, ax = plt.subplots(figsize=(7, 4.3))
    cmap = plt.get_cmap("viridis")
    for i, b in enumerate(counts):
        c = jobs.stack_runs(res, [f"sched_B{b}_{o}_run{r}" for r in range(runs)])
        ax.plot(points, c.mean(axis=(0, 2)), "o-", color=cmap(i / max(len(counts) - 1, 1)), label=f"B={b}")
    ax.set_xlabel("Number of opponent hands observed")
    ax.set_ylabel("Average chips won per hand")
    ax.set_title(f"Learning curves by bucket count vs {o}{note}")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"exp3_learning_curves_{o}.png"), dpi=150)
    plt.close(fig)

    harness.save(os.path.join(out_dir, "summary.json"), dict(summary, config=cfg), cfg)
    for o, v in summary["per_opponent"].items():
        print(f"{o:8s} best B = {v['best_B']}   " +
              "  ".join(f"B{b} {v['adaptive_final'][b][0]:+.2f}" for b in counts))
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out_dir}")


if __name__ == "__main__":
    main()
