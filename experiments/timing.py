"""Step A: per-hand cost under full parallel load (12 jobs at once), on DEV opponents/deals only.
    python3 -m experiments.timing"""

import os
import time

from experiments import harness, jobs
from pokerai.opponents import DEV_TYPES

if __name__ == "__main__":
    cfg = harness.load_config()
    out_dir = os.path.join(harness.ROOT, "results", "dryrun_timing")
    js = [{"id": f"timing_{d}_run{r}", "kind": "schedule", "cfg": cfg, "opponent": d, "run": 100 + r,
           "deals": ["dev", cfg["test_deals"], d], "test_points": [0, 100]}
          for d in DEV_TYPES for r in range(3)]
    t0 = time.time()
    res = jobs.run_jobs(js, out_dir, fresh=True)
    wall = time.time() - t0
    secs = [r["seconds"] for r in res.values()]
    eval_hands = 2 * 2 * cfg["test_deals"]          # 2 test points x deals x 2 seat-swapped games
    learn_hands = 100
    print(f"jobs: {len(js)}, wall {wall:.0f}s, per job mean {sum(secs) / len(secs):.0f}s "
          f"({eval_hands} evaluation + {learn_hands} learning hands)")
    print(f"=> ~{sum(secs) / len(secs) / (eval_hands + learn_hands):.3f} s per hand under full load")
