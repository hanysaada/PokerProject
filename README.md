# Adaptive Poker Agent

Heads-up limit Texas Hold'em agent that **learns its opponent's strategy from observed hands** and uses it in
Monte Carlo + Expectimax decisions.

AI project, course 236502, Technion, Spring 2026 — Hany Saada, Mohammad Zahalka.

## The idea in short
- Hands are grouped into **5 strength buckets** per street (by equity against a random hand).
- The agent keeps a table **P_learned(fold / call / raise | bucket, situation)** for the opponent. It starts from a
  generic model (**P_default**: "stronger hands fold less and bet more") and is updated after every hand:
  **hard updates** when cards are shown, **soft updates** (spread over buckets by the opponent's likely range) when
  they are not.
- Decisions: Bayesian **hand reading** of the opponent's range → **Monte Carlo** equity → depth-limited
  **Expectimax** to the end of the betting round, with **branch-specific ranges** (a caller's range ≠ a raiser's).
- Compared against a worst-case **minimax** agent, a **generic** Expectimax agent (P_default), and a **reference**
  agent that is given the opponent's true strategy (P_true), on four simulated opponents (Nit, TAG, Calling Station,
  LAG).

## Main results
- vs worst-case/minimax: **+0.5 to +1.2 chips/hand** for every opponent.
- vs the generic agent: **small gain** — significant against the Calling Station when both independent test sets are
  pooled (+0.11 chips/hand), not significant for the others; the generic agent is already close to the
  perfect-model reference.
- The agent **reliably learns** every opponent (model error to the true strategy e.g. 0.19 → 0.035 vs the Station;
  type identified in 10/10 runs), mostly within ~200 hands.
- Ablations: 5 buckets is enough (2–3 are worse), soft updates are essential (hard-only learning gets worse over
  time), P_default as the starting model is worth 0.2–0.6 chips/hand, end-of-round search depth beats both shallower
  and deeper variants.

**Final report:** [docs/Adaptive_Poker_Agent_Final_Report_v6.pdf](docs/Adaptive_Poker_Agent_Final_Report_v6.pdf).
Plain-language walk-through of everything: [docs/understanding_report.md](docs/understanding_report.md).
Full design, decisions and results log: [PROJECT_PLAN.md](PROJECT_PLAN.md).

## Repository layout
```
pokerai/        the agent: cards, evaluator, engine, buckets, models, opponents, hand reading,
                Monte Carlo, Expectimax, agents, learning, stats
experiments/    development phase, freeze, core experiments, secondary experiments, job runner, plots
tests/          unit tests (python -m unittest)
demos/          small demos + a terminal tool to watch or play hands
config/         configuration (frozen: git tag frozen-v1), P_default and opponent style tables
data/           precomputed bucket calibration data
results/        all experiment results (raw per-run JSON, summaries, figures, logs)
docs/           understanding report, proposal generator and figures
```

## Requirements
Python 3.12 with `numpy` and `matplotlib`. No other dependencies.

```
pip install numpy matplotlib
```

## Usage
Run all tests (~1 minute):
```
python3 -m unittest discover -s tests -t .
```

Watch the agent play, or play against it yourself:
```
python3 -m demos.play watch --agent adaptive --opponent nit --hands 5
python3 -m demos.play play --agent generic
```

Reproduce the experiments (long: hours on a laptop; every job is saved and resumable):
```
python3 -m experiments.run_experiments --dry-run      # tiny pipeline check
python3 -m experiments.dev_phase mc                   # development phase: mc, precheck, evalsize, alpha
python3 -m experiments.freeze --test-deals 1000       # freeze the configuration
python3 -m experiments.run_experiments --workers 8    # Experiments 1 + 2
python3 -m experiments.secondary <id> --workers 8     # e3 e4 e5 e6 e7 e8 l1 l2 s1 s2 c1
```
Final scripts refuse to run unless the configuration matches the frozen one (`results/FROZEN.json`).

## References
1. D. Billings, A. Davidson, J. Schaeffer, D. Szafron. The Challenge of Poker. Artificial Intelligence 134 (2002).
2. F. Southey et al. Bayes' Bluff: Opponent Modelling in Poker. UAI 2005.
3. D. Billings et al. Approximating Game-Theoretic Optimal Strategies for Full-scale Poker. IJCAI 2003.
4. D. Billings et al. Game Tree Search with Adaptation in Stochastic Imperfect-Information Games. CG 2004.
5. B. Hoehn, F. Southey, R. Holte, V. Bulitko. Effective Short-Term Opponent Exploitation in Simplified Poker. AAAI 2005.
