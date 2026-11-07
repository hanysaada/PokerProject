"""Phase 3 - secondary experiments (PROJECT_PLAN.md section 15). All use the frozen config; every one is
reported whatever it shows. Outputs: results/secondary/<id>/ (raw/, summary.json, figures).

    python3 -m experiments.secondary <id> [--dry-run] [--workers N]

  e3  opponent-type identification (analysis of the core Exp 2 learning hands; no new games)
  e4  Monte Carlo sample count: estimation error, decision time, decision stability (N = 100..5000)
  e5  Expectimax depth: one step (pot odds) vs end of round (design) vs next street
  e6  starting model: equal-probability prior instead of P_default
  e7  sanity check: opponent plays exactly P_default (curve should stay flat, model error small)
  e8  style-switching opponent (Nit for 100 hands, then LAG): fading counts 0.98 vs none
  l1  number of buckets used by the agent (lecturer); opponent keeps V3's 5-bucket P_true
  l2  hard-only vs hard+soft updates (lecturer)
  s1  alpha sensitivity on the test opponents (the frozen alpha stays the one used for the core results)
  s2  independent replication of Experiments 1 + 2 with a new seed root
  c1  cap-corrected counting (post-hoc, after the E7 finding): E7 + Exp 2 with cap_counting 'ratio' / 'skip'
"""

import argparse
import copy
import json
import os
import time
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from experiments import harness, jobs, run_experiments  # noqa: E402
from experiments.freeze import require_frozen  # noqa: E402
from pokerai.stats import bootstrap_diff_ci, bootstrap_mean_ci  # noqa: E402

BASE = os.path.join(harness.ROOT, "results", "secondary")
CORE = os.path.join(harness.ROOT, "results", "final")
SHORT_POINTS = [0, 100, 300, 1000]
COLORS = plt.get_cmap("tab10")


# ---------------------------------------------------------------- helpers
def sched(cfg, jid, opponent, run, deals, **kw):
    return dict({"id": jid, "kind": "schedule", "cfg": cfg, "opponent": opponent, "run": run, "deals": deals}, **kw)


def static(cfg, jid, opponent, agent, deals, **kw):
    return dict({"id": jid, "kind": "static", "cfg": cfg, "opponent": opponent, "agent": agent, "deals": deals}, **kw)


def ci(x, cfg, seed=0):
    bs = cfg["bootstrap"]
    return bootstrap_mean_ci(np.asarray(x), bs["resamples"], bs["confidence"], seed=seed)


def diff(a, b, cfg):
    bs = cfg["bootstrap"]
    return bootstrap_diff_ci(np.asarray(a), np.asarray(b), bs["resamples"], bs["confidence"])


def curves_plot(path, title, series, flat=None, xlabel="Number of opponent hands observed", cfg=None):
    """series: {label: (points, chips[runs, points, deals])}; flat: {label: chips[deals]}."""
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for i, (label, (pts, arr)) in enumerate(series.items()):
        stats = [ci(arr[:, k, :], cfg, seed=k) for k in range(arr.shape[1])]
        ax.fill_between(pts, [s[1] for s in stats], [s[2] for s in stats], color=COLORS(i), alpha=0.12, lw=0)
        ax.plot(pts, [s[0] for s in stats], "o-", color=COLORS(i), lw=1.8, ms=4, label=label)
    for j, (label, x) in enumerate((flat or {}).items()):
        ax.axhline(np.mean(x), ls=("--", ":", "-.")[j % 3], color="gray", lw=1.1, label=label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Average chips won per hand")
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def core_static(o, kind):
    with open(os.path.join(CORE, "raw", f"static_{kind}_{o}.json")) as f:
        return np.array(json.load(f)["chips"])


def core_runs(o, runs):
    return [os.path.join(CORE, "raw", f"sched_{o}_run{r}.json") for r in range(runs)]


def finish(out, summary, cfg):
    harness.save(os.path.join(out, "summary.json"), dict(summary, config=cfg), cfg)
    print(json.dumps(summary, indent=1, default=lambda x: round(x, 3) if isinstance(x, float) else str(x))[:4000])


# ---------------------------------------------------------------- experiments
def e3(cfg, out, dry, workers):
    """Type identification from the core runs' learning hands (labels every 10 hands)."""
    src = os.path.join(harness.ROOT, "results", "dryrun" if dry else "final")
    summary, fig, ax = {}, *plt.subplots(figsize=(7, 4))
    for i, o in enumerate(cfg["opponents"]):
        runs = []
        for r in range(cfg["runs"][o]):
            with open(os.path.join(src, "raw", f"sched_{o}_run{r}.json")) as f:
                runs.append(json.load(f))
        summary[o] = run_experiments.type_identification(runs, o)
        hands = [h for h, _ in runs[0]["type_labels"]]
        frac = [np.mean([r["type_labels"][k][1] == run_experiments.EXPECTED_BOX[o] for r in runs])
                for k in range(len(hands))]
        ax.plot(hands, frac, color=COLORS(i), label=o)
    ax.set_xlabel("Number of opponent hands observed")
    ax.set_ylabel("Fraction of runs with the correct VPIP/AF box")
    ax.set_ylim(-0.05, 1.05)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "e3_type_identification.png"), dpi=150)
    plt.close(fig)
    finish(out, {"per_opponent": summary}, cfg)


def _e4_job(args):
    cfg, spots, n = args
    from pokerai.agents import make_agent
    from pokerai.hand_range import read_range
    from pokerai.montecarlo import equity
    harness.apply_config(cfg)
    agent = make_agent("generic", seed=1, mc_samples=n)
    eq, acts, t_dec = {"a": [], "b": [], "ref": []}, {"a": [], "b": []}, 0.0
    for i, v in enumerate(spots):
        r = read_range(agent.model, v.hole, v.pub, 1 - v.player)
        for tag in ("a", "b"):
            rng = np.random.default_rng(harness.seed(cfg, "dev", "e4", tag, n, i))
            eq[tag].append(equity(v.hole, v.pub.board, r.w, n, rng))
            agent.search.rng = np.random.default_rng(harness.seed(cfg, "dev", "e4-dec", tag, n, i))
            t0 = time.perf_counter()
            acts[tag].append(agent.search.choose(v.hole, v.pub, r)[0])
            t_dec += time.perf_counter() - t0
        eq["ref"].append(equity(v.hole, v.pub.board, r.w, 20000,
                                np.random.default_rng(harness.seed(cfg, "dev", "e4-ref", i))))
    err = np.abs(np.array(eq["a"]) - np.array(eq["ref"]))
    return n, {"mean_abs_equity_error": float(err.mean()), "p95_abs_equity_error": float(np.quantile(err, 0.95)),
               "seconds_per_decision": t_dec / (2 * len(spots)),
               "decision_stability_two_seeds": float(np.mean(np.array(acts["a"]) == np.array(acts["b"]))),
               "decisions": acts["a"]}


def e4(cfg, out, dry, workers):
    from experiments.dev_phase import mc_spots
    ns, n_spots = ([50, 100], 8) if dry else ([100, 500, 1000, 5000], 300)
    spots = mc_spots(cfg, n_spots)
    with Pool(workers) as pool:
        res = dict(pool.map(_e4_job, [(cfg, spots, n) for n in ns]))
    top = max(ns)
    for n in ns:
        res[n]["agreement_with_N_max"] = float(np.mean(np.array(res[n]["decisions"]) == np.array(res[top]["decisions"])))
        del res[n]["decisions"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, key, lab in zip(axes, ("mean_abs_equity_error", "seconds_per_decision", "decision_stability_two_seeds"),
                            ("mean |equity error|", "seconds per decision", "same decision, two seeds")):
        ax.plot(ns, [res[n][key] for n in ns], "o-")
        ax.set_xscale("log")
        ax.set_xticks(ns, [str(n) for n in ns])
        ax.minorticks_off()
        ax.set_xlabel("MC samples per estimate")
        ax.set_title(lab, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "e4_mc_samples.png"), dpi=150)
    plt.close(fig)
    finish(out, {"spots": len(spots), "spots_from": "development opponents D1-D4", "results": res}, cfg)


def e5(cfg, out, dry, workers):
    depths = ["one_step", "round", "next_street"]
    adaptive_runs = 1 if dry else 5
    js = []
    for o in cfg["opponents"]:
        for d in depths:
            n = cfg["test_deals"] if d != "next_street" else max(cfg["test_deals"] // 2, 1)
            deals = ["test", n, o]
            js.append(static(cfg, f"generic_{d}_{o}", o, "generic", deals, depth=d))
            js.append(static(cfg, f"reference_{d}_{o}", o, "reference", deals, depth=d))
            src = core_runs(o, adaptive_runs) if not dry else [os.path.join(harness.ROOT, "results", "dryrun", "raw",
                                                                            f"sched_{o}_run0.json")]
            for r, path in enumerate(src):
                js.append(static(cfg, f"adaptive_{d}_{o}_run{r}", o, "adaptive", deals, depth=d, counts_from=path))
    res = jobs.run_jobs(js, out, workers, fresh=dry, name="sec_e5")
    summary = {}
    for o in cfg["opponents"]:
        summary[o] = {}
        for d in depths:
            ad = np.array([res[f"adaptive_{d}_{o}_run{r}"]["chips"] for r in range(adaptive_runs)])
            secs = np.mean([res[f"adaptive_{d}_{o}_run{r}"]["seconds"] for r in range(adaptive_runs)])
            hands = 2 * ad.shape[1]
            summary[o][d] = {"adaptive": ci(ad, cfg), "generic": ci(res[f"generic_{d}_{o}"]["chips"], cfg),
                             "reference": ci(res[f"reference_{d}_{o}"]["chips"], cfg),
                             "adaptive_seconds_per_hand": secs / hands, "eval_deals": ad.shape[1]}
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(cfg["opponents"]))
    for j, d in enumerate(depths):
        m = [summary[o][d]["adaptive"][0] for o in cfg["opponents"]]
        e = [[summary[o][d]["adaptive"][0] - summary[o][d]["adaptive"][1] for o in cfg["opponents"]],
             [summary[o][d]["adaptive"][2] - summary[o][d]["adaptive"][0] for o in cfg["opponents"]]]
        ax.bar(x + (j - 1) * 0.27, m, 0.27, yerr=e, capsize=3, color=COLORS(j), label=d)
    ax.set_xticks(x, cfg["opponents"])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Adaptive agent, chips per hand (95% CI)")
    ax.set_title("E5: search depth")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "e5_depth.png"), dpi=150)
    plt.close(fig)
    finish(out, {"per_opponent": summary, "note": "next_street uses half the evaluation deals (cost)"}, cfg)


def _variant_curves(cfg, out, dry, workers, name, variants, runs, points, opponents=None, compare_core=False):
    """variants: {label: dict of schedule-job extras (+ optional 'cfg' overrides)}."""
    opponents = opponents or cfg["opponents"]
    js = []
    for o in opponents:
        deals = ["test", cfg["test_deals"], o]
        for label, extra in variants.items():
            extra = dict(extra)
            c = dict(cfg, **extra.pop("cfg", {}))
            opp = extra.pop("opponent", o)
            for r in range(runs):
                js.append(sched(c, f"{label}_{o}_run{r}", opp, r, deals, test_points=points, **extra))
        for k in ("generic", "reference"):
            js.append(static(cfg, f"static_{k}_{o}", extra_opp(variants, o), k, deals))
    res = jobs.run_jobs(js, out, workers, fresh=dry, name=f"sec_{name}")
    summary = {}
    for o in opponents:
        series = {lab: (points, jobs.stack_runs(res, [f"{lab}_{o}_run{r}" for r in range(runs)])) for lab in variants}
        flat = {f"generic": np.array(res[f"static_generic_{o}"]["chips"]),
                f"reference": np.array(res[f"static_reference_{o}"]["chips"])}
        curves_plot(os.path.join(out, f"{name}_{o}.png"), f"{name.upper()} vs {o}", series, flat, cfg=cfg)
        summary[o] = {}
        for lab, (_, arr) in series.items():
            dist = np.nanmean([res[f"{lab}_{o}_run{r}"]["model_distance"] for r in range(runs)], axis=0).tolist()
            summary[o][lab] = {"curve": [ci(arr[:, k, :], cfg, k) for k in range(arr.shape[1])],
                               "gain_last_minus_first": diff(arr[:, -1, :], arr[:, 0, :], cfg),
                               "model_distance_mean": dist}
        labs = list(variants)
        if len(labs) > 1:
            first = series[labs[0]][1][:, -1, :]
            summary[o]["final_differences_vs_" + labs[0]] = {
                lab: diff(series[lab][1][:, -1, :], first, cfg) for lab in labs[1:]}
    return summary, points


def extra_opp(variants, o):
    for extra in variants.values():
        if "opponent" in extra:
            return extra["opponent"]
    return o


def e6(cfg, out, dry, workers):
    runs, pts = (1, [0, 10]) if dry else (5, SHORT_POINTS)
    s, _ = _variant_curves(cfg, out, dry, workers, "e6", {"p_default_prior": {}, "equal_prior": {"prior": "equal"}},
                           runs, pts)
    finish(out, {"per_opponent": s, "runs": runs, "points": pts}, cfg)


def e7(cfg, out, dry, workers):
    runs, pts = (2, [0, 10, 20]) if dry else (10, list(range(0, 1001, 100)))
    s, _ = _variant_curves(cfg, out, dry, workers, "e7", {"vs_p_default_player": {"opponent": "p_default"}},
                           runs, pts, opponents=["p_default_player"])
    finish(out, {"per_opponent": s, "runs": runs, "points": pts,
                 "expectation": "flat curve at the generic level; small model error"}, cfg)


def e8(cfg, out, dry, workers):
    runs, pts = (1, [0, 5, 10, 20]) if dry else (10, [0, 50, 100, 120, 150, 200, 300, 500, 1000])
    switch = "switch:nit:lag:5" if dry else "switch:nit:lag:100"
    s, _ = _variant_curves(cfg, out, dry, workers, "e8",
                           {"no_fading": {"opponent": switch}, "fading_0.98": {"opponent": switch, "decay": 0.98}},
                           runs, pts, opponents=["switching"])
    finish(out, {"per_opponent": s, "runs": runs, "points": pts, "opponent": switch,
                 "note": "evaluated against the style the opponent plays at each test point; flat lines are vs LAG"},
           cfg)


def l1(cfg, out, dry, workers):
    counts, runs, pts, opps = ([3, 5], 1, [0, 10], cfg["opponents"][:1]) if dry else \
        ([2, 3, 4, 5, 6, 7, 8, 10], 5, SHORT_POINTS, cfg["opponents"])
    js = []
    for o in opps:
        deals = ["test", cfg["test_deals"], o]
        js.append(static(cfg, f"static_reference_{o}", o, "reference", deals, opp_buckets=5))
        for b in counts:
            js.append(static(cfg, f"static_generic_B{b}_{o}", o, "generic", deals, agent_buckets=b, opp_buckets=5))
            for r in range(runs):
                js.append(sched(cfg, f"sched_B{b}_{o}_run{r}", o, r, deals, test_points=pts, agent_buckets=b,
                                opp_buckets=5))
    res = jobs.run_jobs(js, out, workers, fresh=dry, name="sec_l1")
    summary = {}
    fig, axes = plt.subplots(1, len(opps), figsize=(4.2 * len(opps), 4), squeeze=False)
    for ax, o in zip(axes[0], opps):
        final = {b: jobs.stack_runs(res, [f"sched_B{b}_{o}_run{r}" for r in range(runs)])[:, -1, :] for b in counts}
        ad = {b: ci(final[b], cfg, b) for b in counts}
        ge = {b: ci(res[f"static_generic_B{b}_{o}"]["chips"], cfg, b) for b in counts}
        ref = np.array(res[f"static_reference_{o}"]["chips"])
        summary[o] = {"adaptive_final": ad, "generic": ge, "reference": ci(ref, cfg),
                      "best_B": max(counts, key=lambda b: ad[b][0]),
                      "diff_vs_B5": {b: diff(final[b], final[5], cfg) for b in counts if b != 5} if 5 in counts else {}}
        x = np.array(counts)
        ax.errorbar(x, [ad[b][0] for b in counts], yerr=[[ad[b][0] - ad[b][1] for b in counts],
                                                         [ad[b][2] - ad[b][0] for b in counts]],
                    fmt="o-", capsize=3, color=COLORS(0), label=f"adaptive after {pts[-1]} hands")
        ax.plot(x, [ge[b][0] for b in counts], "s:", color=COLORS(1), label="generic with B buckets")
        ax.axhline(ref.mean(), ls="--", color="gray", lw=1, label="reference (true P_true)")
        ax.set_title(o)
        ax.set_xticks(x)
        ax.set_xlabel("number of buckets used by the agent")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Average chips won per hand")
    axes[0][0].legend(frameon=False, fontsize=7)
    fig.suptitle("L1: number of buckets")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "l1_bucket_count.png"), dpi=150)
    plt.close(fig)
    for o in opps:
        series = {f"B={b}": (pts, jobs.stack_runs(res, [f"sched_B{b}_{o}_run{r}" for r in range(runs)]))
                  for b in counts}
        curves_plot(os.path.join(out, f"l1_curves_{o}.png"), f"L1 learning curves by bucket count vs {o}", series,
                    cfg=cfg)
    finish(out, {"per_opponent": summary, "bucket_counts": counts, "runs": runs, "points": pts}, cfg)


def l2(cfg, out, dry, workers):
    runs, pts = (1, [0, 10]) if dry else (10, list(range(0, 1001, 100)))
    s, _ = _variant_curves(cfg, out, dry, workers, "l2",
                           {"hard_and_soft": {}, "hard_only": {"cfg": {"learning_mode": "hard_only"}}}, runs, pts)
    finish(out, {"per_opponent": s, "runs": runs, "points": pts}, cfg)


def s1(cfg, out, dry, workers):
    alphas, runs, pts = ([1, 20], 1, [0, 10]) if dry else ([1, 5, 10, 20], 5, SHORT_POINTS)
    variants = {f"alpha_{a}": {"cfg": {"alpha": a}} for a in alphas}
    s, _ = _variant_curves(cfg, out, dry, workers, "s1", variants, runs, pts)
    fig, axes = plt.subplots(1, len(cfg["opponents"]), figsize=(4 * len(cfg["opponents"]), 3.6), squeeze=False)
    for ax, o in zip(axes[0], cfg["opponents"]):
        m = [s[o][f"alpha_{a}"]["curve"][-1] for a in alphas]
        ax.errorbar(alphas, [x[0] for x in m], yerr=[[x[0] - x[1] for x in m], [x[2] - x[0] for x in m]],
                    fmt="o-", capsize=3)
        ax.axvline(cfg["alpha"], ls=":", color="gray")
        ax.set_xscale("log")
        ax.set_xticks(alphas, [str(a) for a in alphas])
        ax.set_title(o)
        ax.set_xlabel("alpha (dotted = frozen)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel(f"chips/hand after {pts[-1]} hands")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "s1_alpha.png"), dpi=150)
    plt.close(fig)
    finish(out, {"per_opponent": s, "alphas": alphas, "frozen_alpha": cfg["alpha"], "runs": runs, "points": pts}, cfg)


def s2(cfg, out, dry, workers):
    c = dict(copy.deepcopy(cfg), seed_root=9_000_001)
    res = jobs.run_jobs(run_experiments.build_jobs(c), out, workers, fresh=dry, name="sec_s2")
    summary = run_experiments.summarize(c, res, out, title_note=" [replication, new seeds]")
    run_experiments.print_summary(summary)


def c1(cfg, out, dry, workers):
    """Cap-corrected counting (post-hoc, after the E7 finding; PROJECT_PLAN section 16).
    Same seeds as E7 and the core Exp 2, so every difference is paired and caused only by the counting rule.
      E7 part : opponent = P_default, cap_counting 'ratio' and 'skip' vs the frozen E7 ('v3')
      Exp 2   : the four test opponents, cap_counting 'ratio' vs the frozen core runs ('v3')"""
    e7_src = os.path.join(harness.ROOT, "results", "dryrun_secondary" if dry else "secondary", "e7", "raw")
    core_src = os.path.join(harness.ROOT, "results", "dryrun" if dry else "final", "raw")
    e7_runs, e7_pts = (2, [0, 10, 20]) if dry else (10, list(range(0, 1001, 100)))
    core_runs = {o: (1 if dry else cfg["runs"][o]) for o in cfg["opponents"]}
    js = []
    for mode in ("ratio", "skip"):
        c = dict(cfg, cap_counting=mode)
        for r in range(e7_runs):
            js.append(sched(c, f"e7_{mode}_run{r}", "p_default", r, ["test", cfg["test_deals"], "p_default_player"],
                            test_points=e7_pts))
    c = dict(cfg, cap_counting="ratio")
    for o in cfg["opponents"]:
        for r in range(core_runs[o]):
            js.append(sched(c, f"core_ratio_{o}_run{r}", o, r, ["test", cfg["test_deals"], o],
                            agreement_deals=cfg.get("agreement_deals", 0)))
    res = jobs.run_jobs(js, out, workers, fresh=dry, name="sec_c1")

    def load(path):
        with open(path) as f:
            return json.load(f)

    from pokerai.models import LearnedModel, load_p_default
    pd = load_p_default()

    def learned_rows(runs_json):
        """Mean learned (F, C, R) in the re-raise situation for Strong and Very Strong."""
        out_rows = {}
        for k, name in ((3, "S"), (4, "VS")):
            vals = []
            for rj in runs_json:
                m = LearnedModel(pd, cfg["alpha"])
                m.counts = np.array(rj["counts"])
                if rj.get("cap_counts"):
                    m.cap_counts = np.array(rj["cap_counts"])
                m._cache = None
                vals.append(m.probs(3, k))
            out_rows[name] = np.mean(vals, axis=0).round(3).tolist()
        return out_rows

    summary = {"e7": {}, "exp2": {}}
    v3_runs = [load(os.path.join(e7_src, f"vs_p_default_player_p_default_player_run{r}.json")) for r in range(e7_runs)]
    summary["e7"]["true_P_default"] = {"S": pd.probs(3, 3).round(3).tolist(), "VS": pd.probs(3, 4).round(3).tolist()}
    series = {"v3 (frozen)": (e7_pts, np.array([r["chips"] for r in v3_runs]))}
    for mode, runs_json in (("v3", v3_runs),) + tuple(
            (m, [res[f"e7_{m}_run{r}"] for r in range(e7_runs)]) for m in ("ratio", "skip")):
        summary["e7"][mode] = {"model_distance_mean": np.nanmean([r["model_distance"] for r in runs_json], axis=0).tolist(),
                               "reraise_rows_learned": learned_rows(runs_json),
                               "final_chips": ci(np.array([r["chips"][-1] for r in runs_json]), cfg)}
        if mode != "v3":
            series[mode] = (e7_pts, np.array([r["chips"] for r in runs_json]))
    curves_plot(os.path.join(out, "c1_e7_chips.png"), "C1: E7 sanity check with cap-corrected counting", series, cfg=cfg)
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, mode in enumerate(("v3", "ratio", "skip")):
        ax.plot(e7_pts, summary["e7"][mode]["model_distance_mean"], "o-", color=COLORS(i), label=mode)
    ax.set_xlabel("Number of opponent hands observed")
    ax.set_ylabel("model error (visit-weighted half-L1 to truth)")
    ax.set_title("C1: E7 model error by cap-counting rule")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "c1_e7_model_error.png"), dpi=150)
    plt.close(fig)

    for o in cfg["opponents"]:
        old = [load(os.path.join(core_src, f"sched_{o}_run{r}.json")) for r in range(core_runs[o])]
        new = [res[f"core_ratio_{o}_run{r}"] for r in range(core_runs[o])]
        a_old, a_new = np.array([r["chips"] for r in old]), np.array([r["chips"] for r in new])
        gen = np.array(load(os.path.join(core_src, f"static_generic_{o}.json"))["chips"])
        summary["exp2"][o] = {
            "v3_final": ci(a_old[:, -1, :], cfg), "ratio_final": ci(a_new[:, -1, :], cfg),
            "ratio_minus_v3_final": diff(a_new[:, -1, :], a_old[:, -1, :], cfg),
            "ratio_minus_generic_final": diff(a_new[:, -1, :], gen, cfg),
            "v3_minus_generic_final": diff(a_old[:, -1, :], gen, cfg),
            "model_distance_v3": np.nanmean([r["model_distance"] for r in old], axis=0).tolist(),
            "model_distance_ratio": np.nanmean([r["model_distance"] for r in new], axis=0).tolist(),
            "agreement_v3": np.mean([r["agreement"] for r in old], axis=0).tolist() if old[0].get("agreement") else [],
            "agreement_ratio": np.mean([r["agreement"] for r in new], axis=0).tolist() if new[0].get("agreement") else []}
        pts = old[0]["hands"]
        curves_plot(os.path.join(out, f"c1_exp2_{o}.png"), f"C1: Exp 2 vs {o}, frozen vs cap-corrected",
                    {"v3 (frozen)": (pts, a_old), "ratio (cap-corrected)": (pts, a_new)},
                    {"generic": gen}, cfg=cfg)
    finish(out, summary, cfg)


EXPERIMENTS = {"c1": c1, "e3": e3, "e4": e4, "e5": e5, "e6": e6, "e7": e7, "e8": e8, "l1": l1, "l2": l2, "s1": s1, "s2": s2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=sorted(EXPERIMENTS))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    cfg = harness.load_config()
    if args.dry_run:
        cfg.update(run_experiments.DRY)
        out = os.path.join(harness.ROOT, "results", "dryrun_secondary", args.exp)
    else:
        require_frozen(cfg)
        out = os.path.join(BASE, args.exp)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    EXPERIMENTS[args.exp](cfg, out, args.dry_run, args.workers)
    print(f"{args.exp} done in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
