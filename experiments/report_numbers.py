"""Every number used in the final report, recomputed from results/**/raw (review finding m12).

    python3 -m experiments.report_numbers            prints and writes results/report_numbers.txt

Only reads committed raw results; uses the project's own bootstrap (2,000 resamples, seed 0). Sections follow the
report's tables. Pooled numbers stack the two test sets side by side (run i of the core next to run i of S2).
"""

import json
import os
import sys

import numpy as np

from experiments import harness
from pokerai.models import LearnedModel, load_p_default, total_variation
from pokerai.opponents import p_true
from pokerai.stats import bootstrap_diff_ci, bootstrap_mean_ci

R = os.path.join(harness.ROOT, "results")
OPP = ("station", "nit", "tag", "lag")
NAME = {"station": "Calling Station", "nit": "Nit", "tag": "TAG", "lag": "LAG"}
OUT = []


def p(*a):
    OUT.append(" ".join(str(x) for x in a))


def load(*parts):
    with open(os.path.join(R, *parts)) as f:
        return json.load(f)


def ci(x, seed=0):
    m, lo, hi = bootstrap_mean_ci(np.asarray(x), 2000, 0.95, seed=seed)
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def d(a, b):
    m, lo, hi = bootstrap_diff_ci(np.asarray(a), np.asarray(b), 2000, 0.95)
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def static(base, kind, o):
    return np.array(load(base, "raw", f"static_{kind}_{o}.json")["chips"])


def runs(base, o, n=10, prefix="sched"):
    return [load(base, "raw", f"{prefix}_{o}_run{r}.json") for r in range(n)]


def chips(rs, point=-1):
    return np.array([r["chips"][point] for r in rs])


def main():
    core, s2 = "final", os.path.join("secondary", "s2")

    p("== Table 3 / Experiment 1 (core): chips per hand, 95% CI; adaptive frozen at 1,000 hands")
    for o in OPP:
        rs = runs(core, o)
        a, g, m, f = chips(rs), static(core, "generic", o), static(core, "minimax", o), static(core, "reference", o)
        p(f"{NAME[o]:16s} minimax {ci(m)}  generic {ci(g)}  adaptive {ci(a, seed=len(rs[0]['hands']) - 1)}  reference {ci(f)}")  # seed as in summary.json
        p(f"{'':16s} adaptive-minimax {d(a, m)}  adaptive-generic {d(a, g)}  adaptive-reference {d(a, f)}")
        p(f"{'':16s} reference-generic {d(f, g)}  generic-minimax (Expectimax vs worst case, same model) {d(g, m)}")

    p("\n== Table 4 / Experiment 2: curve (mean of 10 runs) and gain 1000 - 0 (= adaptive - generic by construction)")
    for o in OPP:
        rs = runs(core, o)
        curve = np.array([r["chips"] for r in rs]).mean(axis=(0, 2))
        p(f"{NAME[o]:16s} " + " ".join(f"{h}:{v:.2f}" for h, v in zip(rs[0]["hands"], curve))
          + f"  gain {d(chips(rs, -1), chips(rs, 0))}")

    p("\n== Table 5: model error (visit-weighted) and agreement; 0-hand error unweighted and weighted by final visits")
    pd = load_p_default()
    for o in OPP:
        rs = runs(core, o)
        dist = np.mean([r["model_distance"] for r in rs], axis=0)
        agree = np.mean([r["agreement"] for r in rs], axis=0)
        w = np.mean([np.array(r["counts"]).sum(axis=-1) for r in rs], axis=0)
        d0w = total_variation(pd, p_true(o), w)
        p(f"{NAME[o]:16s} error 0/100/200/1000 {dist[0]:.3f} {dist[1]:.3f} {dist[2]:.3f} {dist[-1]:.3f}"
          f"  remaining {dist[-1] / dist[0]:.0%} (weighted 0-hand {d0w:.3f} -> {dist[-1] / d0w:.0%})"
          f"  first-100 share {(dist[0] - dist[1]) / (dist[0] - dist[-1]):.0%}  agreement {agree[0]:.3f} -> {agree[-1]:.3f}")

    p("\n== Table 6 / S2 replication and pooled (exploratory) adaptive - generic at 1,000 hands")
    for o in OPP:
        a1, g1 = chips(runs(core, o)), static(core, "generic", o)
        a2, g2 = chips(runs(s2, o)), static(s2, "generic", o)
        f2 = static(s2, "reference", o)
        e1, l1_, h1 = bootstrap_diff_ci(a1, g1, 2000)
        e2, l2_, h2 = bootstrap_diff_ci(a2, g2, 2000)
        z = (e1 - e2) / np.hypot((h1 - l1_) / 3.92, (h2 - l2_) / 3.92)
        p(f"{NAME[o]:16s} S2 generic {g2.mean():.2f} adaptive {a2.mean():.2f} reference {f2.mean():.2f} | core {d(a1, g1)}"
          f"  S2 {d(a2, g2)}  pooled {d(np.hstack([a1, a2]), np.hstack([g1, g2]))}  core-vs-S2 z={z:+.2f}")

    p("\n== Table 12: reference - generic (core / S2 / pooled)")
    for o in OPP:
        f1, g1, f2, g2 = static(core, "reference", o), static(core, "generic", o), static(s2, "reference", o), static(s2, "generic", o)
        p(f"{NAME[o]:16s} {d(f1, g1)}  {d(f2, g2)}  {d(np.hstack([f1, f2]), np.hstack([g1, g2]))}")

    p("\n== Section 8.1: deal-level noise, run spread, differing deals, power")
    for o in OPP:
        rs = runs(core, o)
        a, g = chips(rs), static(core, "generic", o)
        p(f"{NAME[o]:16s} SD per deal generic {g.std(ddof=1):.2f}  SD(mean-of-runs - generic) {np.std(a.mean(0) - g, ddof=1):.2f}"
          f"  SD(single run - generic) {np.std(a - g, axis=1, ddof=1).min():.2f}-{np.std(a - g, axis=1, ddof=1).max():.2f}"
          f"  run means {a.mean(1).min():.2f}-{a.mean(1).max():.2f}  run0 deals differing {np.mean(a[0] != g):.0%}")
    for sd in (1.6, 2.0, 2.2):
        p(f"  80% power, alpha 0.05, SD {sd}: deals for 0.10 -> {((1.96 + 0.84) * sd / 0.10) ** 2:,.0f}; "
          f"for 0.05 -> {((1.96 + 0.84) * sd / 0.05) ** 2:,.0f}; minimum detectable effect with 1,000 deals "
          f"{2.8 * sd / np.sqrt(1000):.2f}")

    p("\n== V3 diagnostic: chips per hand DURING learning, mean per 100-hand block (core; learning deals, one seat)")
    for o in OPP:
        b = np.mean([r["learning_block_chips"] for r in runs(core, o)], axis=0)
        p(f"{NAME[o]:16s} " + " ".join(f"{x:+.2f}" for x in b) + f"  overall {b.mean():+.2f}")

    p("\n== E3 type identification (core learning hands)")
    s = load(core, "summary.json")["exp2"]
    for o in OPP:
        t = s[o]["type_identification"]
        h = [x for x in t["hands_until_correct_per_run"] if x is not None]
        p(f"{NAME[o]:16s} correct at end {t['correct_at_end_fraction']:.0%}  median {np.median(h):.0f}  max {max(h)}")

    p("\n== Table 8 (L2, E6) and Table 9 (S1)")
    l2 = load("secondary", "l2", "summary.json")["per_opponent"]
    e6 = load("secondary", "e6", "summary.json")["per_opponent"]
    s1 = load("secondary", "s1", "summary.json")
    for o in OPP:
        hs, ho = l2[o]["hard_and_soft"], l2[o]["hard_only"]
        p(f"{NAME[o]:16s} L2 hard+soft {hs['curve'][-1][0]:.2f} hard-only curve "
          + " ".join(f"{c[0]:.2f}" for c in ho["curve"])
          + f"  diff {l2[o]['final_differences_vs_hard_and_soft']['hard_only'][0]:+.2f}"
          f"  error {hs['model_distance_mean'][-1]:.3f}/{ho['model_distance_mean'][-1]:.3f}")
        pe, eq = e6[o]["p_default_prior"], e6[o]["equal_prior"]
        p(f"{'':16s} E6 P_default {pe['curve'][0][0]:.2f}->{pe['curve'][-1][0]:.2f}  equal {eq['curve'][0][0]:.2f}->"
          f"{eq['curve'][-1][0]:.2f}  diff@1000 {e6[o]['final_differences_vs_p_default_prior']['equal_prior'][0]:+.2f}")
        p(f"{'':16s} S1 " + "  ".join(f"a{a}: " + "/".join(f"{c[0]:.2f}" for c in s1["per_opponent"][o][f"alpha_{a}"]["curve"][1:])
                                     for a in s1["alphas"]))
    p("  S1 significance at every point (all alpha pairs, paired CIs):")
    for o in OPP:
        sig = []
        for i, a in enumerate(s1["alphas"]):
            for b in s1["alphas"][i + 1:]:
                ra = [load("secondary", "s1", "raw", f"alpha_{a}_{o}_run{r}.json") for r in range(5)]
                rb = [load("secondary", "s1", "raw", f"alpha_{b}_{o}_run{r}.json") for r in range(5)]
                for k, h in enumerate(ra[0]["hands"][1:], start=1):
                    m, lo, hi = bootstrap_diff_ci(chips(ra, k), chips(rb, k), 2000)
                    if lo > 0 or hi < 0:
                        sig.append(f"a{a}-a{b}@{h}")
        p(f"    {NAME[o]:16s} significant: {sig or 'none'}")

    p("\n== Table 10 (E7 / C1) and C1 on Exp 2")
    c1 = load("secondary", "c1", "summary.json")
    for m in ("v3", "ratio", "skip"):
        e = c1["e7"][m]
        dm = e["model_distance_mean"]
        p(f"  {m:6s} error @100/@300/@1000 {dm[1]:.3f} {dm[3]:.3f} {dm[-1]:.3f}  re-raise S {e['reraise_rows_learned']['S']}"
          f"  VS {e['reraise_rows_learned']['VS']}")
    for o in OPP:
        v = c1["exp2"][o]
        p(f"  {NAME[o]:16s} ratio-v3 {v['ratio_minus_v3_final'][0]:+.2f}  error {v['model_distance_v3'][-1]:.3f} -> "
          f"{v['model_distance_ratio'][-1]:.3f}")

    p("\n== Table 11 (E5) on the same first 500 test deals")
    for o in OPP:
        get = {dp: np.array([load("secondary", "e5", "raw", f"adaptive_{dp}_{o}_run{r}.json")["chips"][:500]
                             for r in range(5)]) for dp in ("one_step", "round", "next_street")}
        p(f"{NAME[o]:16s} " + "  ".join(f"{dp} {get[dp].mean():.2f}" for dp in get)
          + f"  one-round {d(get['one_step'], get['round'])}  next-round {d(get['next_street'], get['round'])}")

    p("\n== E4, E8, L1")
    for n, v in load("secondary", "e4", "summary.json")["results"].items():
        p(f"  E4 N={n}: error {v['mean_abs_equity_error']:.4f}  s/decision {v['seconds_per_decision']:.3f}  "
          f"two-seed stability {v['decision_stability_two_seeds']:.2f}  vs N=5000 {v['agreement_with_N_max']:.2f}")
    e8 = load("secondary", "e8", "summary.json")
    for lab in ("no_fading", "fading_0.98"):
        v = e8["per_opponent"]["switching"][lab]
        p(f"  E8 {lab}: " + " ".join(f"{h}:{c[0]:.2f}" for h, c in zip(e8["points"], v["curve"])))
    l1 = load("secondary", "l1", "summary.json")
    for o in OPP:
        v = l1["per_opponent"][o]
        p(f"  L1 {NAME[o]:16s} best B {v['best_B']}  " + "  ".join(f"B{b} {x[0]:+.2f}" for b, x in v["diff_vs_B5"].items()))

    path = os.path.join(R, "secondary", "agreement_ceiling", "summary.json")
    if os.path.exists(path):
        p("\n== Decision-agreement ceiling (reference vs reference, different MC seed, first 100 test deals)")
        for o, v in load("secondary", "agreement_ceiling", "summary.json")["per_opponent"].items():
            p(f"  {NAME[o]:16s} {v['agreement_reference_vs_reference']:.3f}")

    text = "\n".join(OUT)
    print(text)
    with open(os.path.join(R, "report_numbers.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    sys.exit(main())
