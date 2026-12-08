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
- Predicting the opponent's replies (Expectimax) vs assuming the worst (minimax), same untuned model:
  **+0.33 to +1.15 chips/hand** for every opponent; the learning agent vs minimax: +0.54 to +1.18.
- Learning vs the generic (non-learning) agent: **small and not robust**. Main test set: significant only against
  the Calling Station (+0.20 [+0.07, +0.33]); an independent replication with new seeds did not repeat it (+0.01).
  Pooling both test sets (exploratory, decided after the replication): Calling Station +0.11 [+0.01, +0.20],
  borderline. Even the agent given the opponent's true strategy gains only 0.09–0.22 over the generic agent.
- The agent **reliably learns** every opponent (model error to the true strategy e.g. 0.19 → 0.035 vs the Station,
  replicated almost exactly; decision agreement with a perfect-model agent at 97–98% of its measured ceiling; type
  identified in 10/10 runs), mostly within ~200 hands.
- Ablations: 5 buckets is enough (2–3 are worse), soft updates are essential (hard-only learning gets worse over
  time), P_default as the starting model is worth 0.2–0.6 chips/hand, end-of-round search depth beats both shallower
  and deeper variants. A sanity check with a known answer exposed a counting bias at the raise cap, fixed afterwards
  (C1, post-hoc) without changing any conclusion.

**Final report:** [docs/Adaptive_Poker_Agent_Final_Report.pdf](docs/Adaptive_Poker_Agent_Final_Report.pdf) (20 pages, simplified after the lecturer's feedback). Earlier versions: v7 (`docs/Adaptive_Poker_Agent_Final_Report_v7.pdf`, LaTeX source in `docs/report_src/`) and v6.
Plain-language walk-through of everything: [docs/understanding_report.md](docs/understanding_report.md).
Full design, decisions and results log: [PROJECT_PLAN.md](PROJECT_PLAN.md).

## Code structure

### How one decision flows through the code
```
match.play_hand ──► agents.PokerAgent.act(view)            view = own cards + public state (engine.PlayerView)
                      │
                      ├─ hand_range.read_range ─► buckets.bucket_all        Step 1: Bayes over all 1,326 hands
                      │
                      └─ expectimax.Expectimax.choose                        Steps 2–4: look ahead, pick max EV
                            ├─ hand_range.response_probs / branch           predicted replies + branch ranges
                            └─ montecarlo.equity ─► evaluator.eval_hands    chance of winning at round ends
after the hand:
match.record_for ──► agents.PokerAgent.end_hand ──► learning.update         Step 5: hard / soft update
                                                       └─ models.LearnedModel.add / add_cap
```

### `pokerai/` — the agent and the game
| File | What it does |
|---|---|
| `cards.py` | Cards as integers 0–51, the 1,326 two-card combos, parsing/printing, blocked-card masks |
| `evaluator.py` | Fast vectorised 7-card hand ranking (millions of hands per second); `showdown` |
| `engine.py` | Heads-up limit rules as pure functions: blinds, legal actions, raise cap, situations, payoffs, `PlayerView` (hides the opponent's cards) |
| `match.py` | Plays one hand between two agents; builds the `HandRecord` the learner receives |
| `buckets.py` | Hand strength = equity vs a random hand; 5 (or B) buckets per street from stored quantiles |
| `models.py` | Opponent tables: `TableModel` (P_default, P_true), `LearnedModel` (P_learned with Dirichlet prior α, fading, raise-cap counts), model error |
| `opponents.py` | Builds P_true for Nit / TAG / Station / LAG and dev opponents from style numbers; `SimOpponent`; switching opponents |
| `hand_range.py` | The opponent's range: Bayes update per action, predicted replies, branch-specific ranges, bucket mass |
| `montecarlo.py` | Equity against a weighted range (Monte Carlo; exact on the river) |
| `expectimax.py` | Depth-limited Expectimax / Minimax to the end of the betting round; depth variants used in E5 |
| `agents.py` | One `PokerAgent` class; `make_agent` builds minimax / generic / adaptive / reference |
| `learning.py` | Hard and soft updates after a hand; hard-only, fading and raise-cap counting options |
| `stats.py` | Paired bootstrap confidence intervals |
| `playerstats.py` | VPIP / aggression statistics (style check and type identification only) |

### `experiments/` — running and analysing the experiments
| File | What it does |
|---|---|
| `harness.py` | Seeds, test deals, seat-swapped evaluation, the learning schedule, config hash |
| `jobs.py` | Parallel, resumable job runner; saves every job's raw result and a log |
| `dev_phase.py`, `run_dev_phase.sh` | Development phase (dev opponents only): MC samples, style pre-check, evaluation size, α |
| `freeze.py` | Freezes the configuration; final scripts refuse to run on a different config |
| `run_experiments.py` | Experiments 1 + 2 (core) and their summary and figures |
| `secondary.py` | Additional experiments E3–E8, L1, L2, S1, S2, C1 |
| `agreement_ceiling.py` | Decision-agreement ceiling diagnostic |
| `report_numbers.py` | Recomputes every number in the report from `results/**/raw` |
| `plots.py` | Learning-curve and bar figures |
| `run_all.sh` | Runs core + all secondary experiments unattended (commits after each step) |
| `timing.py` | Per-hand speed check under parallel load |

### Tests and demos
- `tests/` — unit tests per module (`test_<module>.py`), plus `test_experiment_features.py`, `test_cap_counting.py`,
  `test_bucket_count.py`. `tests/external/` has optional cross-checks against the pokerkit library (not run by default).
- `demos/` — `play.py` (watch or play hands in the terminal), `demo_engine.py`, `demo_buckets.py`,
  `demo_opponents.py`, `demo_range.py`, `demo_decisions.py`, `demo_learning.py`, `bench_agents.py` (speed). Run with
  `python3 -m demos.<name>`.

### Configuration and data
| File | Contents |
|---|---|
| `config/config.json` | The frozen experiment configuration (α, MC samples, test deals, runs, seed root, success criteria) |
| `config/p_default.json` | The generic starting model P_default |
| `config/p_true_styles.json` | Style numbers and situation adjustments that define the simulated opponents |
| `data/preflop_equity.npy` | Pre-flop equity of every two-card combo |
| `data/bucket_cutoffs.json` | Equity quantile grid per street (bucket limits for any number of buckets) |
| `data/type_lines.json` | VPIP / aggression dividing lines for opponent-type labels |

### Results (`results/`)
| Folder / file | Contents |
|---|---|
| `final/` | Experiments 1 + 2: `summary.json`, figures, `raw/` (one JSON per learning run or agent: per-deal chips, model error, agreement, learned counts, seeds) |
| `secondary/<id>/` | One folder per additional experiment (e3–e8, l1, l2, s1, s2, c1, agreement_ceiling), same layout |
| `dev/` | Development-phase choices (MC, pre-check, evaluation size, α) |
| `FROZEN.json` | Hash of the frozen configuration |
| `report_numbers.txt` | Output of `experiments/report_numbers.py` |
| `logs/` | One timestamped log per run |

### Documents (`docs/`)
| File | Contents |
|---|---|
| `Adaptive_Poker_Agent_Final_Report.pdf` | **The final report** (v6 and v7 = earlier versions; v7 LaTeX source in `report_src/`) |
| `understanding_report.md` | Informal plain-language summary of the whole project |
| `walkthrough/` | Two real hands traced step by step, including every table update (`make_walkthrough.py` regenerates it) |
| `explainer/` | 10-slide picture explainer, as PNGs, PDF and a short video |
| `review/` | Independent review prompt, its findings, and the resulting report corrections |
| `literature_notes.md` | What the cited papers say about prior strength and Monte Carlo samples |
| `generate_proposal_short.py`, `proposal_figures/` | Proposal generator and its figures (the design document and proposal PDFs are not in the repository) |

## Requirements
Python 3.12 with the versions in `requirements.txt` (numpy 2.2.6, matplotlib 3.10.3). Results are bit-for-bit
reproducible only with the same numpy version, because the seeded random-number algorithms can change between
numpy releases.

```
pip install -r requirements.txt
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

Print every number used in the final report, recomputed from the committed raw results (seconds):
```
python3 -m experiments.report_numbers        # also writes results/report_numbers.txt
```

## Reproducing the experiments
Long: about 12 hours on an 8-core laptop in total. Every job is saved as soon as it finishes and finished jobs are
skipped, so any step can be stopped and restarted. Keep the computer awake (macOS: `caffeinate -i -s <command>`).

1. **Pipeline check** (seconds): `python3 -m experiments.run_experiments --dry-run`
2. **Development phase** (development opponents only), in this order — or all at once with
   `./experiments/run_dev_phase.sh`:
   ```
   python3 -m experiments.dev_phase mc          # Monte Carlo sample count
   python3 -m experiments.dev_phase precheck    # opponent style check; writes data/type_lines.json
   python3 -m experiments.dev_phase evalsize    # confidence-interval width vs number of test deals
   python3 -m experiments.dev_phase alpha       # prior strength alpha
   ```
3. **Freeze** the configuration: `python3 -m experiments.freeze --test-deals 1000`.
   Final scripts refuse to run unless the configuration matches `results/FROZEN.json`. (The freeze hashes the
   configuration and data files; the code used for all locked experiments is git tag `frozen-v1`.)
4. **Experiments 1 + 2**: `python3 -m experiments.run_experiments --workers 8`
5. **Secondary experiments**: `python3 -m experiments.secondary <id> --workers 8` with id in
   `e3 e7 e4 e6 e8 l2 s1 l1 s2 e5 c1`. Order matters: `e3`, `e5` and `c1` read the results of step 4, and `c1` also
   reads `e7`.
6. **Agreement ceiling** (diagnostic): `python3 -m experiments.agreement_ceiling`

`./experiments/run_all.sh 8` runs steps 4–5 unattended. **It commits the results to git after every step**
(`git add results PROJECT_PLAN.md; git commit`), so run it in a clone you are happy to commit to.

## References
1. D. Billings, A. Davidson, J. Schaeffer, D. Szafron. The Challenge of Poker. Artificial Intelligence 134 (2002).
2. F. Southey et al. Bayes' Bluff: Opponent Modelling in Poker. UAI 2005.
3. D. Billings et al. Approximating Game-Theoretic Optimal Strategies for Full-scale Poker. IJCAI 2003.
4. D. Billings et al. Game Tree Search with Adaptation in Stochastic Imperfect-Information Games. CG 2004.
5. B. Hoehn, F. Southey, R. Holte, V. Bulitko. Effective Short-Term Opponent Exploitation in Simplified Poker. AAAI 2005.
