"""Step C: freeze the configuration before any final run.

Writes the tuned alpha and Monte Carlo sample count (results/tuning/tuning.json) into
config/config.json and records the config hash in results/FROZEN.json. Final experiment scripts
refuse to run if the current config hash differs from the frozen one.

    python3 -m experiments.freeze
"""

import json
import os
import time

from experiments import harness

FROZEN_FILE = os.path.join(harness.ROOT, "results", "FROZEN.json")


def require_frozen(cfg: dict) -> str:
    """Raise unless `cfg` is exactly the frozen configuration. Returns the hash."""
    if not os.path.exists(FROZEN_FILE):
        raise SystemExit("configuration is not frozen yet: run python3 -m experiments.freeze")
    with open(FROZEN_FILE) as f:
        frozen = json.load(f)
    h = harness.config_hash(cfg)
    if h != frozen["config_hash"]:
        raise SystemExit(f"config hash {h} differs from the frozen {frozen['config_hash']}; refusing to run")
    return h


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-deals", type=int, default=None,
                    help="override the evaluation size chosen in development (V3 16 allows this in development)")
    ap.add_argument("--reason", default="")
    args = ap.parse_args()
    dev = os.path.join(harness.ROOT, "results", "dev")
    with open(os.path.join(dev, "mc.json")) as f:
        mc = json.load(f)
    with open(os.path.join(dev, "alpha.json")) as f:
        alpha = json.load(f)
    with open(os.path.join(dev, "evalsize.json")) as f:
        evalsize = json.load(f)
    if not os.path.exists(os.path.join(harness.ROOT, "data", "type_lines.json")):
        raise SystemExit("run the precheck step first (it writes data/type_lines.json)")
    with open(harness.CONFIG_FILE) as f:
        cfg = json.load(f)
    cfg["alpha"] = alpha["chosen"]
    cfg["mc_samples"] = mc["chosen"]
    cfg["test_deals"] = args.test_deals or evalsize["chosen_deals"]
    cfg["runs"] = {o: 10 for o in cfg["opponents"]}
    cfg["agreement_deals"] = 100
    cfg["_note"] = "FROZEN for final runs (PROJECT_PLAN section 15, phase 1 step 5). Do not edit; results/FROZEN.json holds the hash."
    with open(harness.CONFIG_FILE, "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    h = harness.config_hash(cfg)
    os.makedirs(os.path.dirname(FROZEN_FILE), exist_ok=True)
    with open(FROZEN_FILE, "w") as f:
        json.dump({"config_hash": h, "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "alpha": cfg["alpha"], "mc_samples": cfg["mc_samples"], "test_deals": cfg["test_deals"],
                   "runs": cfg["runs"], "test_deals_reason": args.reason}, f, indent=2)
    print(f"frozen: alpha={cfg['alpha']} mc_samples={cfg['mc_samples']} test_deals={cfg['test_deals']} "
          f"runs={cfg['runs']} hash={h}")
    print("now commit and tag:  git add -A && git commit -m 'Freeze config' && git tag frozen-v1")


if __name__ == "__main__":
    main()
