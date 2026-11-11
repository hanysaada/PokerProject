# Independent review of the Adaptive Poker Agent project

You are an independent reviewer. Two students built this project for a university AI course (Technion 236502).
Most of the code, the experiments and an internal results log were produced with an AI assistant; the final report
was written by one of the students. Your job is to find what is **wrong, unsupported, or unclear** before they hand
it in. You have no stake in it — be skeptical and specific. Do not praise; report problems.

## Where things are (repository root: `/Users/hanysa/Desktop/poker`)
- `docs/AI_Poker_Design_Document_v3.pdf` — the original design (the "V3" design). Treat it as the specification.
- `docs/AI_Poker_Project_Proposal.pdf` — the submitted proposal; `docs/AI_Poker_Project_Proposal-2.pdf` has the
  lecturer's comments.
- `docs/Adaptive_Poker_Agent_Final_Report_v6.pdf` — **the final report to be submitted** (26 pages).
- `docs/understanding_report.md` — an informal plain-language summary.
- `PROJECT_PLAN.md` — implementation plan, decisions and the full results log (sections 10–19).
- `pokerai/` — the agent (engine, evaluator, buckets, models, opponents, hand reading, Monte Carlo, Expectimax,
  agents, learning, stats). `experiments/` — experiment scripts. `tests/` — unit tests. `config/`, `data/`.
- `results/` — all committed results: `results/final/` (main experiments), `results/secondary/<id>/`
  (E3–E8, L1, L2, S1, S2, C1), `results/dev/` (tuning). Each has `summary.json`, figures, and `raw/` per-run JSON.
- Git history (`git log`) shows the order of work; tag `frozen-v1` is the frozen configuration.

## Rules
- **Do not modify, move or delete any existing file.** Do not commit, push or change git state.
- You may read everything, run `python3 -m unittest discover -s tests -t .` (~1 min), run the dry runs
  (`python3 -m experiments.run_experiments --dry-run`, `python3 -m experiments.secondary <id> --dry-run`), and write
  small throwaway scripts **under `/tmp`** to recompute numbers from `results/**/raw/*.json`.
- Do **not** run the full experiments (they take hours). Do not install packages.
- Write your output **only** to `docs/review/review_findings.md` (create it).

## What to review (in this priority order)
1. **Report claims vs. evidence.** For every number, table and claim in the final report, check it against
   `results/` (recompute from `raw/` where possible) and against the code. Flag anything wrong, rounded misleadingly,
   cherry-picked, or stated more strongly than the evidence supports (e.g. "significant", "reliably", "essential").
2. **Correctness of the code that produces the results.** Especially: the learning updates (`pokerai/learning.py`,
   `pokerai/models.py` — hard/soft updates, the Dirichlet formula, the raise-cap counting and its "ratio" fix),
   hand reading (`pokerai/hand_range.py`), Expectimax and leaf values (`pokerai/expectimax.py`), the game engine
   payoffs/legal actions (`pokerai/engine.py`), bucket computation (`pokerai/buckets.py`), and the evaluation harness
   (`experiments/harness.py`: seat swap, common random numbers, frozen copies, seeds). Look for bugs that would
   change results, and for information leaks (does the learning agent ever see P_true or the opponent's hidden cards?).
3. **Experimental methodology and statistics.** Train/dev/test separation, whether anything was tuned on test data,
   whether the bootstrap (`pokerai/stats.py`) resamples correctly for paired and multi-run comparisons, multiple
   comparisons, power, whether the replication and the pooled analysis are interpreted correctly, and whether the
   post-hoc fix (C1) is presented honestly.
4. **Faithfulness to the design (V3) and the proposal.** Deviations that are not documented, or documented but not
   justified. Whether the lecturer's comments on the proposal are addressed.
5. **Clarity of the final report** for a course grader: unclear explanations, undefined terms, missing information
   a grader would expect, inconsistencies between sections, figure/table problems.
6. **Reproducibility.** Can someone clone the repo and reproduce the numbers from the README instructions?

## Output format (`docs/review/review_findings.md`)
1. **Verdict** — 3–5 sentences: is it ready to submit, and what must be fixed first.
2. **Findings**, most severe first. For each:
   - **ID and severity:** `CRITICAL` (a result or main claim is wrong), `MAJOR` (a claim is unsupported/misleading, or
     a bug that could change a number), `MINOR` (inaccuracy that does not change conclusions), `CLARITY` (report
     wording/presentation).
   - **Where:** report page/section/table, and/or `file:line`.
   - **What is wrong** (one or two sentences).
   - **Evidence:** the exact number/line you checked, and how (command or script you ran, with its output).
   - **Suggested fix** (concrete).
   - **Confidence:** `verified` (you reproduced it) or `suspected` (needs checking).
3. **What you checked and found correct** — a short list, so the authors know what was covered.
4. **What you could not check** and why.

Be concrete. A finding without evidence or a location is not useful. If you are unsure, say so and mark it
`suspected`. Do not report style preferences as problems unless they hurt understanding.
