"""Parallel job runner shared by all experiment scripts.

Every job's raw result is saved as its own JSON file in <out_dir>/raw/<job_id>.json together with
the config hash and seeds, as soon as the job finishes. Jobs whose file already exists are
skipped, so an interrupted run can be resumed by starting the same command again.

Job = dict(id=..., kind="schedule"|"static", cfg=..., ...). Everything must be JSON-serializable.
"""

import json
import os
import shutil
import time
from multiprocessing import Pool

import numpy as np

from experiments import harness
from pokerai.opponents import p_true


def deals_for(cfg, spec):
    family, n, key = spec
    return harness.make_deals(cfg, family, n, key)


def _opp_model(job):
    return p_true(job["opponent"], num_buckets=job.get("opp_buckets"))


def _run(job):
    cfg = job["cfg"]
    harness.apply_config(cfg)
    t0 = time.time()
    deals = deals_for(cfg, job["deals"])
    if job["kind"] == "schedule":
        r = harness.learning_schedule(cfg, job["opponent"], job["run"], deals, family_eval=job["deals"][0],
                                      opp_model=_opp_model(job), test_points=job.get("test_points"),
                                      agent_buckets=job.get("agent_buckets"))
        out = {"hands": r.hands, "chips": r.chips, "model_distance": r.model_distance,
               "learning_block_chips": r.learning_block_chips, "counts": r.counts}
    elif job["kind"] == "static":
        chips = harness.static_agent_results(cfg, job["agent"], job["opponent"], deals, job["deals"][0],
                                             opp_model=_opp_model(job), agent_buckets=job.get("agent_buckets"))
        out = {"chips": chips.tolist()}
    else:
        raise ValueError(job["kind"])
    meta = {k: v for k, v in job.items() if k != "cfg"}
    return job["id"], dict(out, job=meta, seconds=round(time.time() - t0, 1),
                           config_hash=harness.config_hash(cfg), cfg=cfg)


def run_jobs(jobs, out_dir, workers=None, log=print, fresh=False):
    """fresh=True (dry runs only) deletes earlier raw files of this out_dir first."""
    raw = os.path.join(out_dir, "raw")
    if fresh and os.path.isdir(raw):
        if "dryrun" not in os.path.basename(out_dir.rstrip("/")):
            raise ValueError("fresh=True is only allowed for dry-run folders")
        shutil.rmtree(raw)
    os.makedirs(raw, exist_ok=True)
    todo = [j for j in jobs if not os.path.exists(os.path.join(raw, j["id"] + ".json"))]
    log(f"{len(jobs)} jobs, {len(jobs) - len(todo)} already done, running {len(todo)} "
        f"on {workers or os.cpu_count()} workers -> {out_dir}")
    t0 = time.time()
    if todo:
        with Pool(workers or os.cpu_count()) as pool:
            for k, (job_id, result) in enumerate(pool.imap_unordered(_run, todo), 1):
                with open(os.path.join(raw, job_id + ".json"), "w") as f:
                    json.dump(result, f)
                el = time.time() - t0
                log(f"  [{k}/{len(todo)}] {job_id} ({result['seconds']}s)  elapsed {el / 60:.1f} min, "
                    f"eta {el / k * (len(todo) - k) / 60:.1f} min", flush=True)
    return load_results(out_dir, [j["id"] for j in jobs])


def load_results(out_dir, ids):
    res = {}
    for i in ids:
        with open(os.path.join(out_dir, "raw", i + ".json")) as f:
            res[i] = json.load(f)
    return res


def stack_runs(results, ids):
    """[runs, points, deals] array of chips for schedule jobs."""
    return np.array([results[i]["chips"] for i in ids])
