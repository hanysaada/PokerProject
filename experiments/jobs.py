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
from pokerai.opponents import opponent_model


def deals_for(cfg, spec):
    family, n, key = spec
    return harness.make_deals(cfg, family, n, key)


def _opp_model(job):
    """Fixed opponent model for the job, or None to let harness use the opponent spec name."""
    if job.get("opp_buckets") is None or job["opponent"].startswith("switch:"):
        return None
    return opponent_model(job["opponent"], num_buckets=job["opp_buckets"])


def _run(job):
    cfg = job["cfg"]
    harness.apply_config(cfg)
    t0 = time.time()
    if job["kind"] == "schedule":
        deals = deals_for(cfg, job["deals"])
        r = harness.learning_schedule(cfg, job["opponent"], job["run"], deals, family_eval=job["deals"][0],
                                      opp_model=_opp_model(job), test_points=job.get("test_points"),
                                      agent_buckets=job.get("agent_buckets"), prior=job.get("prior", "p_default"),
                                      decay=job.get("decay"), agreement_deals=job.get("agreement_deals", 0))
        out = {"hands": r.hands, "chips": r.chips, "model_distance": r.model_distance, "agreement": r.agreement,
               "learning_block_chips": r.learning_block_chips, "type_labels": r.type_labels, "counts": r.counts,
               "cap_counts": r.cap_counts}
    elif job["kind"] == "static":
        deals = deals_for(cfg, job["deals"])
        counts = None
        if job.get("counts_from"):
            with open(job["counts_from"]) as f:
                counts = json.load(f)["counts"]
        chips = harness.static_agent_results(cfg, job["agent"], job["opponent"], deals, job["deals"][0],
                                             opp_model=_opp_model(job), agent_buckets=job.get("agent_buckets"),
                                             depth=job.get("depth", "round"), counts=counts)
        out = {"chips": chips.tolist()}
    elif job["kind"] == "stats":
        out = _stats_job(cfg, job)
    else:
        raise ValueError(job["kind"])
    meta = {k: v for k, v in job.items() if k != "cfg"}
    return job["id"], dict(out, job=meta, seconds=round(time.time() - t0, 1),
                           config_hash=harness.config_hash(cfg), cfg=cfg)


def _stats_job(cfg, job):
    """V3 9.4 pre-check chunk: the opponent (or a P_default player) plays `hands` vs the generic agent."""
    from pokerai import engine
    from pokerai.agents import make_agent
    from pokerai.match import play_hand
    from pokerai.opponents import SimOpponent
    from pokerai.playerstats import PlayerStats
    agent = make_agent("generic", seed=harness.seed(cfg, "dev", "precheck-agent", job["opponent"], job["chunk"]),
                       mc_samples=cfg["mc_samples"])
    opp = SimOpponent(opponent_model(job["opponent"]), harness.seed(cfg, "dev", "precheck-opp", job["opponent"],
                                                                    job["chunk"]))
    rng = np.random.default_rng(harness.seed(cfg, "dev", "precheck-deals", job["opponent"], job["chunk"]))
    st = PlayerStats()
    for i in range(job["hands"]):
        st.add(play_hand(engine.make_deal(rng), i % 2, (agent, opp), notify=False), 1)
    return {"stats": st.__dict__}


def run_jobs(jobs, out_dir, workers=None, log=None, fresh=False, name=None):
    """fresh=True (dry runs only) deletes earlier raw files of this out_dir first. Progress goes to
    stdout and to results/logs/<name>_<timestamp>.log (a new file for every run)."""
    raw = os.path.join(out_dir, "raw")
    if fresh and os.path.isdir(raw):
        if "dryrun" not in out_dir:
            raise ValueError("fresh=True is only allowed for dry-run folders")
        shutil.rmtree(raw)
    os.makedirs(raw, exist_ok=True)
    dry = "dryrun" in out_dir
    log_dir = os.path.join(harness.ROOT, "results", "dryrun_logs" if dry else "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"{name or os.path.basename(out_dir.rstrip('/'))}_"
                                     f"{time.strftime('%Y%m%d-%H%M%S')}.log")
    logf = open(log_path, "a")

    def _log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()
        if log is not None:
            log(msg)

    todo = [j for j in jobs if not os.path.exists(os.path.join(raw, j["id"] + ".json"))]
    workers = workers or os.cpu_count()
    _log(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {len(jobs)} jobs, {len(jobs) - len(todo)} already done, "
         f"running {len(todo)} on {workers} workers -> {out_dir}")
    t0 = time.time()
    if todo:
        with Pool(workers) as pool:
            for k, (job_id, result) in enumerate(pool.imap_unordered(_run, todo), 1):
                # atomic: a stop/crash mid-write can never leave a half file that looks finished
                path = os.path.join(raw, job_id + ".json")
                with open(path + ".tmp", "w") as f:
                    json.dump(result, f)
                os.replace(path + ".tmp", path)
                el = time.time() - t0
                _log(f"  [{k}/{len(todo)}] {job_id} ({result['seconds']}s)  elapsed {el / 60:.1f} min, "
                     f"eta {el / k * (len(todo) - k) / 60:.1f} min")
    _log(f"{time.strftime('%Y-%m-%d %H:%M:%S')} finished in {(time.time() - t0) / 60:.1f} min")
    logf.close()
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
