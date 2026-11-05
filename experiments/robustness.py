"""Step F - robustness checks on the headline opponent (all reported, whatever they show):
  hard_only   : Experiment 2 with hard updates only (lecturer's suggestion)
  replication : Experiment 2 with a completely new seed root (new learning hands AND new test deals)

    python3 -m experiments.robustness [--dry-run]
"""

import argparse
import copy
import os
import time

from experiments import harness, jobs, run_experiments
from experiments.freeze import require_frozen

VARIANTS = {
    "hard_only": {"learning_mode": "hard_only"},
    "replication": {"seed_root": 9_000_001},
}
RUNS = 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    base = harness.load_config()
    if not args.dry_run:
        require_frozen(base)
    o = base["headline_opponent"]
    t0 = time.time()
    for name, change in VARIANTS.items():
        cfg = copy.deepcopy(base)
        cfg.update(change)
        cfg.update({"opponents": [o], "runs": {o: RUNS}})
        if args.dry_run:
            cfg.update(run_experiments.DRY)
            cfg.update(change)
            cfg.update({"opponents": [o], "runs": {o: 2}})
        out_dir = os.path.join(harness.ROOT, "results", ("dryrun_robustness_" if args.dry_run else "robustness_") + name)
        print(f"--- variant {name}: {change}")
        res = jobs.run_jobs(run_experiments.build_jobs(cfg), out_dir, args.workers, fresh=args.dry_run)
        summary = run_experiments.summarize(cfg, res, out_dir,
                                            title_note=f" [{name}]" + (" (DRY RUN)" if args.dry_run else ""))
        run_experiments.print_summary(summary)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
