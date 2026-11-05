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
    with open(os.path.join(harness.ROOT, "results", "tuning", "tuning.json")) as f:
        tuning = json.load(f)
    with open(harness.CONFIG_FILE) as f:
        cfg = json.load(f)
    cfg["alpha"] = tuning["alpha_chosen"]
    cfg["mc_samples"] = tuning["mc_chosen"]
    cfg["_note"] = "FROZEN for final runs (section 12 step C). Do not edit; results/FROZEN.json holds the hash."
    with open(harness.CONFIG_FILE, "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    h = harness.config_hash(cfg)
    os.makedirs(os.path.dirname(FROZEN_FILE), exist_ok=True)
    with open(FROZEN_FILE, "w") as f:
        json.dump({"config_hash": h, "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "alpha": cfg["alpha"], "mc_samples": cfg["mc_samples"]}, f, indent=2)
    print(f"frozen: alpha={cfg['alpha']} mc_samples={cfg['mc_samples']} hash={h}")


if __name__ == "__main__":
    main()
