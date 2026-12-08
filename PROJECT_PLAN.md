# Adaptive Poker Agent - Implementation Plan

Source of truth for the design: `AI_Poker_Design_Document_v3.pdf` ("V3"). This plan only says
**how and in what order we build it**. It adds no new algorithms or experiments. Where V3 is silent
and we must choose a value, it is marked **[DECIDE]** with a proposed default (Section 9).

Stack: Python 3.12, standard library + numpy, matplotlib for plots. No other dependencies.

---

## 1. What we are building (one paragraph)

A heads-up Texas Hold'em engine, four simulated opponents (hidden P_true), and four agents that
share one Monte Carlo + Expectimax engine and differ only in the opponent model they plug in
(minimax / P_default / P_learned / P_true). Then two experiments: (1) compare the four agents,
(2) learning curve of the adaptive agent at 0, 100, ..., 1000 observed hands.

---

## 2. Repository layout (fresh start)

```
poker/
  PROJECT_PLAN.md
  config/
    config.json            all parameters (game, alpha, MC samples, seeds, ...). Frozen before final runs.
    p_default.json         P_default table (copied from V3 section 10)
    p_true_styles.json     c(k), r(k), bet-when-nobody tables (copied from V3 section 9)
  data/
    preflop_buckets.npy    bucket for each of the 1326 hole-card combos (built once)
    bucket_cutoffs.json    equity cut-offs per street (built once)
  pokerai/
    cards.py               card encoding, combos, deck helpers
    evaluator.py           7-card hand evaluator (vectorized)
    buckets.py             equity, cut-offs, bucket lookup + cache
    engine.py              game rules as pure functions
    models.py              TableModel (P_default, P_true), LearnedModel (P_learned)
    opponents.py           builds P_true from style numbers, SimOpponent
    hand_range.py          weighted range over 1326 combos, Bayes reweighting, branching
    montecarlo.py          equity against a weighted range
    expectimax.py          depth-limited search (avg or min at opponent nodes)
    agents.py              Agent interface + the four agent configurations
    learning.py            HandRecord, hard update, soft update
    stats.py               bootstrap confidence intervals
  experiments/
    harness.py             deals, seat swap, play_hand, evaluate, learning schedule
    dev_tune.py            alpha / MC-sample tuning on development opponents
    exp1.py  exp2.py       the two core experiments
    plots.py
  tests/                   one test file per module (Section 7)
  results/                 JSON/CSV per run + final figures (never edited by hand)
```

Everything old in the folder (previous code and documents) is not part of this layout.

---

## 3. Module specifications

### 3.1 cards.py
- Card = int 0..51. `rank = c >> 2` (0 = '2' ... 12 = 'A'), `suit = c & 3`. Ints keep numpy vectorization easy.
- `COMBOS`: array (1326, 2) of all hole-card pairs; `combo_index[c1][c2]`; `blocked_mask(cards) -> bool[1326]` (combos that contain any given card).
- `parse("As")`, `to_str(c)` for readable tests and logs.
- Deck helpers: seeded shuffle (numpy `Generator`), "remaining cards" excluding a set.

### 3.2 evaluator.py
- `eval7(cards[..., 7]) -> int array`, higher = better; ties give equal scores. Score = category * 15^5 + tiebreak digits (kickers in order).
- Fully vectorized (rank-count and suit-count based; straights via bitmask). This is the hot path of the whole project.
- `showdown(holeA, holeB, board) -> +1 / 0 / -1`.
- **Speed gate** (Phase 1): >= ~300k evaluations/second. If it is much slower, stop and revisit the plan (Section 8).

### 3.3 engine.py (rules as pure functions)
Design so Expectimax can copy/step states freely.

- `Deal(hole0, hole1, board5, seed)`: all cards fixed up front from a seed.
- `Public` (frozen dataclass): `street` (0..3), `board_visible`, `contrib[2]` (total chips this hand), `to_act`, `to_call`, `raises` (this round), `acted` (who has acted this round), `folded` (None or player), `round_over`, `button`.
- Actions: `FOLD=0`, `CALL=1` (check if `to_call == 0`), `RAISE=2` (bet if `to_call == 0`).
- `legal_actions(pub)`: no bet -> {CALL(check), RAISE(bet)}; facing bet -> {FOLD, CALL, RAISE}; raise cap reached -> {FOLD, CALL}.
- `situation(pub) -> 0..4` (the learning/model key):
  - 0 = nobody has bet (`to_call == 0`)
  - facing a bet: 1 + 2*earlier_raise + river, with `earlier_raise = (raises >= 2)`, `river = (street == 3)` -> values 1..4. Total 5 situations.
  - The big blind counts as the bet the small blind faces pre-flop; a bet is a raise over 0 (V3 section 1).
- `cap_reached(pub)` is a separate flag; at the cap the model's Raise probability is removed and Fold/Call renormalized (V3 section 1).
- `apply_action(pub, a) -> pub'`: updates contributions and turn. When the round closes it sets `round_over=True` **without** revealing cards (the search needs this).
- `next_street(pub, deal)`: reveals the next board cards, resets round state, sets who acts first (post-flop: non-button first; pre-flop: button/small blind first).
- `payoff(pub, deal) -> (p0, p1)`: chips won/lost over the hand (stack_end - stack_start); handles fold, showdown, split pots. Zero-sum.
- `view(pub, deal, player) -> PlayerView`: **only** what that player may see (own hole cards, visible board, history, pot). The opponent's hole cards are absent. Agents and models only ever receive a `PlayerView` (this is how "P_true never reaches the agent" is enforced structurally).
- Stacks are large enough to never run out (no all-in logic) **[DECIDE game parameters]**.

### 3.4 buckets.py
- Strength of a hole+board on a street = equity vs a uniformly random opponent hand with the remaining board random (V3 section 7). Pre-flop uses no board.
- **Pre-flop:** compute equity for the 169 hand classes once (Monte Carlo, many samples), expand to the 1326 combos, cut at weighted quintiles (each bucket = 20% of combos). Save `data/preflop_buckets.npy`.
- **Flop/turn/river cut-offs:** per street, sample many random (hole, board) pairs, compute equity, take the 20/40/60/80 percentiles. Save `data/bucket_cutoffs.json`. Built once, then frozen.
- `bucket(hole, board) -> 0..4` (0 = Very Weak ... 4 = Very Strong).
- `bucket_all(board, blocked) -> int[1326]` for the hand-reading step, **cached per board**.
- Must be **deterministic**: same (hole, board) always gives the same bucket (seeded equity sampling, or exact enumeration on the river). Buckets never depend on P_learned.
- `NUM_BUCKETS` is read from config (default 5) so the lecturer's "bucket count as a hyperparameter" suggestion stays cheap. Do not run a sweep unless we choose to (Section 9).
- **Speed gate** (Phase 3): computing all buckets for a new flop must take well under ~0.1 s.

### 3.5 models.py (one interface for all opponent models)
Every model answers: `probs(situation, bucket, cap_reached) -> float[3]` over `[fold, call/check, raise/bet]`, with illegal actions at 0 and the rest summing to 1. Vectorized form: `prob_matrix(situation, cap_reached, buckets[n]) -> [n, 3]`.

- `TableModel(table[5 situations, 5 buckets, 3])`: fixed table. Used for **P_default** and **P_true**.
- `LearnedModel(prior=P_default, alpha)`: holds `counts[5, 5, 3]`.
  `probs = (alpha * prior + counts) / (alpha + N)` per row (V3 section 11.2).
  - `copy()` for freezing; `update(...)` only called in learning hands.
  - Row counts start at 0, so a fresh LearnedModel equals P_default exactly.
- The worst-case/minimax agent does not need a model for the min operator, but see Section 9 about its hand reading.

### 3.6 opponents.py
- `build_p_true(x_loose, y_aggressive) -> TableModel` from the V3 section 9 recipe:
  `c(k) = (1-x) c_tight + x c_loose`, `r(k) = (1-y) r_passive + y r_aggressive`, then
  Fold = 1 - c, Call = c(1 - r), Raise = c * r, with the situation adjustments (re-raise, river, cap) and a 1% floor per legal action.
- Test types are the corners: Nit (0,0), TAG (0,1), Calling Station (1,0), LAG (1,1) (x = loose, y = aggressive).
- Development opponents D1-D4: (x, y) in {0.25, 0.75}^2.
- `SimOpponent(table, seed)`: given its own `PlayerView` (own hole cards), computes `bucket`, reads its row, samples an action from its own seeded RNG. Never adapts.
- All numbers are copied from V3 sections 9.1-9.4 into `config/p_true_styles.json`. No new numbers.

### 3.7 hand_range.py
- `Range`: `w[1326]` weights (non-negative, normalized). Initialized uniform over combos not blocked by visible cards.
- `observe(model, pub_before, action, bucket_vec)`: multiply `w[h]` by `model.probs(situation, bucket(h), cap)[action]`, renormalize (hand reading, V3 section 11.7). Blocked combos stay at 0 as new cards appear.
- `response_probs(model, pub, bucket_vec) -> float[3]`: `P(r) = sum_h w[h] * P(r | bucket(h), situation)`.
- `branch(model, pub, r, bucket_vec) -> Range`: `b_r(h) ∝ b(h) * P(r | bucket(h), situation)` (branch-specific ranges, V3 section 12.3).
- `bucket_mass(bucket_vec) -> float[5]`: total weight per bucket (used by the soft update).

### 3.8 montecarlo.py
- `equity(hero_hole, board, range, n, rng) -> float`: sample an opponent hand from the range, deal the rest of the board at random, compare with `eval7`; ties count 1/2. Vectorized over `n` samples. Seeded `Generator`.
- Sample count `n` comes from config (tuned in the dev phase from {200, 500, 1000}).

### 3.9 expectimax.py
- Value of a node = chips gained relative to our stack at the root decision (so Fold at the root = 0).
- Tree = the rest of the current betting round (V3 section 12.2). Nodes:
  - **Our node:** max over legal actions.
  - **Opponent node:** `sum_r P(r) * V(child_r)` (Expectimax) or `min_r V(child_r)` (worst-case baseline). `P(r)` from `response_probs`; the child uses `branch(...)`.
  - **Fold by the opponent:** we win the current pot: `pot - c_since_root`.
  - **Fold by us:** `-c_since_root`.
  - **Round closes (call/check):** Monte Carlo leaf with the **branch's** range: `V = p_win * pot_final - c_since_root`, where `p_win` counts ties as 1/2 (checked against V3 section 14: `0.52*28 - 8`). Future betting rounds are not searched (V3 simplification).
- No chance nodes needed because the tree stops at the end of the round.
- Returns `{action: EV}` and the argmax. Ties broken deterministically (fixed order) so runs reproduce.

### 3.10 agents.py
One class, parameterized, so the four agents provably share all code except the opponent model:

| Agent | Opponent-node operator | Model used for hand reading + reactions | Learns |
|---|---|---|---|
| (a) Worst-case / minimax | min | P_default for ranges **[DECIDE]** | no |
| (b) Generic Expectimax | average | P_default | no |
| (c) Adaptive (ours) | average | LearnedModel (starts = P_default) | yes, only in learning hands |
| (d) Reference | average | P_true | no |

Interface: `begin_hand(view)`, `act(view) -> action` (also exposes the EV dict for logging), `end_hand(record)` (learning agent updates; others ignore).

### 3.11 learning.py
- `HandRecord`: our hole cards, final visible board, and for every **opponent decision**: street, situation, cap flag, action, board visible at that decision; plus the opponent's hole cards **only if shown at showdown**.
- Each opponent decision = one observation, added to its own (situation, bucket, action) cell.
- **Hard update** (cards shown): for each decision, `bucket = bucket(opp_hole, board_at_decision)`; `counts[situation, bucket, action] += 1`.
- **Soft update** (cards hidden): for each decision, weights over buckets = `bucket_mass` of the hand's final range (built with the model **as it was before this hand**, using all of the opponent's actions in the hand), buckets computed on the board at that decision; `counts[situation, k, action] += weight_k` for each k (weights sum to 1).
- Both use the pre-hand model; the model is updated only after all observations of the hand are computed, so a hand never influences its own update.
- Mode flag `hard_and_soft` / `hard_only` exists in config (for the lecturer's ablation; default = both).
- `freeze(model) -> model.copy()` used by the evaluation harness.

### 3.12 stats.py
- `bootstrap_ci(values, n_boot=2000, alpha=0.05)` and paired-difference version. Resampling unit = **test deal** (both seat orders together) and **run**. Seeded.

### 3.13 experiments/
- **Deals:** `make_deals(seed_stream, n)`. Streams: `LEARN(run, j)`, `DEV`, `TEST`. Seed ranges never overlap.
- **Seat swap:** each test deal is played twice with seats and hole cards swapped (V3 section 17.1); the pair's chip results are summed.
- `play_hand(agent, opponent, deal, button) -> (agent_chips, HandRecord)`.
- `evaluate(agent, opponent_factory, deals) -> per-deal chips[]` (agent frozen, no learning).
- `learn_schedule(run_seed, opponent, test_deals, hands=1000, step=100)`: loop: evaluate frozen copy, play 100 learning hands (updating), repeat; returns the 11 test-point results for that run.
- **Exp 1:** agents (a), (b), (d) evaluated once per opponent (they do not learn); agent (c) = frozen model after 1000 learning hands, for each of R runs. Output per-deal chips and paired bootstrap differences.
- **Exp 2:** the learning curve for the Calling Station first (headline), then Nit/TAG/LAG if time allows. Output: mean of R runs with 95% band, plus flat lines for (a), (b), (d).
- **Diagnostic (cheap):** model distance between P_learned and P_true at each test point; winnings during learning per 100-hand block.
- Parallelism: runs are independent, use `multiprocessing` (stdlib), one seed stream per run.
- Every result file stores the config hash and seeds so any number can be regenerated.

---

## 4. Build order (phases, with acceptance tests)

Each phase ends with its tests passing before the next starts.

| # | Phase | Deliverable | Done when |
|---|---|---|---|
| 0 | Decisions + setup | Section 9 resolved, folders, `config.json`, `git init` (or config hashing) | all [DECIDE] items answered |
| 1 | Cards + evaluator | `cards.py`, `evaluator.py` | 5-card category counts match known totals; 7-card = best of 21 five-card subsets on random samples; speed gate met |
| 2 | Engine | `engine.py` + random-agent self-play | chips conserved in 100k random hands; legal-action, cap, blind, order and split-pot tests pass; `view()` never leaks hidden cards |
| 3 | Buckets | `buckets.py`, `data/*` | each bucket holds ~20% of hands per street; determinism test; speed gate met |
| 4 | Models + opponents | `models.py`, `opponents.py`, config tables | every row sums to 1; illegal actions are 0; Nit/TAG/Station/LAG rows match V3 tables; 10k-hand self-play of each style gives VPIP/AF in the expected boxes |
| 5 | Range + Monte Carlo | `hand_range.py`, `montecarlo.py` | MC equity of known matchups (AKs vs QQ ~ 46/54) within tolerance; reweighting concentrates on strong buckets after a raise; branch ranges differ (call vs raise) |
| 6 | Expectimax + agents | `expectimax.py`, `agents.py` | reproduces V3 worked example order of magnitude (Fold 0, Call ~ +6.6, Raise ~ +8.1 with stated inputs); each agent plays full hands vs each opponent without errors; **speed benchmark** recorded |
| 7 | Learning | `learning.py` | synthetic test: feed known-bucket samples from a known table, `P_learned -> table`; alpha=large keeps P_default; hard and soft each add exactly 1 observation per decision; frozen copy unchanged by evaluation |
| 8 | Harness + stats | `harness.py`, `stats.py`, plots | dry run of Exp 1 and Exp 2 on tiny sizes produces the figures end to end |
| 9 | Dev phase | `dev_tune.py` | alpha in {1,5,10,20} and MC samples in {200,500,1000} chosen with the rule fixed in advance; evaluation-hand count chosen; config frozen (tag/hash) |
| 10 | Final runs | `exp1.py`, `exp2.py` | all result files + figures; nothing tuned after this point |
| 11 | Write-up | report | results, honest negatives, limitations |

**Rough effort** (two people, working sessions of a few hours): P0 0.5, P1 1-2, P2 2, P3 1-2, P4 1-2, P5 1-2, P6 2-3, P7 1-2, P8 1-2, P9 1-2 (plus compute), P10 compute-bound, P11 1-2. Total about 15-22 sessions. Compute time dominates P9-P10 (V3 estimates ~3 hours CPU per test opponent at 0.1 s/hand, parallelizable across runs).

**Suggested split after Phase 2** (interfaces frozen):
- Person 1: opponents, models, learning, harness, stats, experiments.
- Person 2: evaluator/buckets (P1, P3), range, Monte Carlo, Expectimax, agents.
- Joint: Phase 0, Phase 6 integration, Phase 9-11.

---

## 5. Reproducibility and honesty rules (from V3 sections 16-19)

- Three seed families: learning, development, test. They never overlap.
- All tuning happens on D1-D4 and dev deals only. Test deals and the four test types are untouched until the config is frozen.
- Frozen means: `config.json` hash (or git tag) recorded in every result file; final runs refuse to start if the hash differs from the recorded one.
- The success criteria are written into `config.json` before the final runs: Question A yes if the adaptive agent beats generic and worst-case with a 95% interval entirely above 0; Question B yes if chips/hand at 1000 hands exceeds 0 hands with a 95% interval entirely above 0. Negative or mixed results are reported the same way.
- P_true is only imported by `opponents.py`, the Reference agent factory, and the measurement code. A test greps the import graph to enforce this.

---

## 6. Parameters (all in config.json)

| Parameter | Value | Where fixed |
|---|---|---|
| Buckets | 5 | before any experiment |
| Situations | 5 (25 rows x 3 actions) | V3 |
| alpha | chosen from {1, 5, 10, 20} | dev phase |
| MC samples per leaf | chosen from {200, 500, 1000} | dev phase |
| Search depth | rest of current betting round | V3 |
| Runs R | 10 | V3 |
| Learning hands / test points | 1000 / 0, 100, ..., 1000 (11 points) | V3 |
| Evaluation hands per test point | ~1000 (chosen in dev from CI width) | dev phase |
| Bootstrap | 2000 resamples, 95% | V3 |
| Game (blinds, raise unit, cap, stacks) | see Section 9 | Phase 0 |

---

## 7. Test plan (summary)

- **cards/evaluator:** known 5-card category totals (2,598,960 hands), 7-card vs brute-force best-of-21, ties, wheel straight (A-2-3-4-5), flush vs straight flush, kickers.
- **engine:** chip conservation, zero-sum payoffs, blinds, who acts first pre/post-flop, raise cap, `situation()` for each of the 5 cases (including pre-flop blind and limped big blind option), fold and showdown payoffs, split pot, `view()` hides opponent cards.
- **buckets:** ~20% per bucket, monotonic in equity, deterministic, same hand can change bucket across streets.
- **models/opponents:** rows normalized; illegal actions zero; V3 numbers reproduced; seeded reproducibility; opponents never change.
- **range/MC:** blocked cards get zero weight; reweighting direction; call-range != raise-range; MC converges as samples grow.
- **expectimax:** terminal values (fold, round-closing call); worked example; min vs average operator; deterministic tie-break.
- **learning:** V3 section 19 checklist: P_learned changes only from observed hands, test games never update, hard/soft each add exactly 1, soft weights use the pre-hand model, convergence on synthetic data, alpha limits (0 data = P_default).
- **harness:** same test deals for every agent, seat swap symmetry, frozen copy not mutated, seeds reproduce results exactly.

---

## 8. Risks and fallbacks

| Risk | Early warning | Fallback (in order) |
|---|---|---|
| Python too slow for MC + buckets | speed gates in P1, P3, P6 | fewer MC samples; precompute/cached bucket tables; `multiprocessing`; fewer runs R; shortened game (pre-flop + flop only, V3's own fallback). Numba or C extensions would break the "numpy only" rule - ask before using |
| High variance, CI too wide | dev-phase CI width | more evaluation deals (cheap for non-learning agents) |
| Adaptive agent does not beat generic | learning curve flat in dev | check alpha, soft-update correctness (synthetic test), then report honestly |
| Soft-update bug biases learning | synthetic convergence test fails | fix before any experiment; keep hard-only mode as comparison |
| Scope creep | new idea mid-project | only after Exp 1 and 2 are done |

Known simplifications kept from V3 (to state in the report): leaf value ignores later betting rounds; opponent model is a single best estimate, not a full Bayesian posterior; opponents depend only on bucket + 3 situation features (no position, no bet size).

---

## 9. Decisions needed in Phase 0 [DECIDE]

1. **Game parameters** (V3 only says "fixed"): proposed small blind 1, big blind 2, one fixed raise unit of 2, max 4 raises per round (a bet counts as the first), stacks 200 (never binding, so no all-in logic), button alternates with the seat swap.
2. **Minimax agent's hand reading:** V3 says the four agents differ only in how they treat the opponent's turns. Proposed: the minimax agent uses P_default for ranges and only replaces the average with a minimum. Alternative: uniform random range.
3. **Bucket equity method:** proposed deterministic seeded Monte Carlo (exact enumeration on the river) with the sample size set by the speed gate.
4. **Lecturer suggestions:** keep `NUM_BUCKETS` and the hard-only mode configurable now (cheap). Only run a bucket-count sweep or a hard-vs-soft comparison if time remains after Exp 1 and 2. A bucket sweep would also need a rule for building P_default when the bucket count is not 5.
5. **Versioning:** the folder is not a git repo. Proposed `git init` and tag the frozen config; otherwise config hashing only.
6. **Deadline / how much compute we have**, to set R, evaluation hands and which opponents get a full learning curve.
7. **Work split** (Section 4 is a proposal).
8. **Count at the raise cap:** V3 adds an opponent's fold/call at the cap to the "earlier raise" row, where Raise was impossible; this slightly lowers that row's Raise estimate. Proposed: follow V3 as written and note it as a limitation.

---

## 10. Working method and section plan (2-3 day schedule)

Claude writes the code; Hany and Mohammad review and steer. The project is built one section at a time.

### Protocol for every section
1. **Mini design note** - Claude posts the interfaces and anything uncertain (~10 lines); reviewers reply OK or correct it.
2. **Build** - Claude implements the section and its tests (plain `unittest`, no extra dependencies).
3. **Demo** - Claude shows real output (printed hands, tables, numbers) and the single command to rerun it. Reviewers check the demo against poker knowledge and V3; reading the code is optional.
4. **Approval** - reviewers approve or request changes. The next section starts only after approval.

### Sections

| # | Section | What is built | What the reviewers check |
|---|---|---|---|
| 1 | Cards + evaluator | card encoding, fast vectorized 7-card ranking | tests pass; sample hands ranked correctly; speed number; cross-check against an external reference evaluator (throwaway environment, not a dependency) |
| 2 | Game engine | heads-up rules: blinds, order, bet/raise cap, showdown, payoffs, hidden-card views | printed hand transcripts; confirm rules and game numbers (blinds 1/2, raise 2, cap 4); a few scripted hands compared with an external engine |
| 3 | Buckets | equity, 5 buckets per street, saved cut-offs | table of example hands -> bucket on each street; ~20% of hands per bucket |
| 4 | Models + opponents | P_default, P_true for Nit/TAG/Station/LAG, simulated opponent, P_learned table | our tables printed next to V3's; each style plays as expected |
| 5 | Hand reading + Monte Carlo | weighted range, Bayes reweighting, branch ranges, equity estimate | known matchups (AK vs QQ ~ 46/54); range strengthens after a raise; call range != raise range |
| 6 | Expectimax + the 4 agents | the search; minimax / generic / adaptive / reference agents | V3's Ace-King example reproduced; EVs printed for a few spots; full hands vs every opponent; speed benchmark and the game-size decision |
| 7 | Learning | hand records, hard and soft updates, freeze | V3's own numbers reproduced (hard: 0.331 -> 0.406 / 0.294; soft: 0.352 / 0.410 / 0.208 / 0.027 / 0.002); synthetic data converges |
| 8 | Experiment harness | deals, seat swap, learning schedule, bootstrap, plots | tiny dry run of both experiments end to end, with a figure |
| 9 | Tune, freeze, final runs | small tuning check, frozen config, Experiments 1 and 2 on 12 cores | the config file, then result tables and figures |
| 10 | Report | results, honest limitations | read-through |

### Schedule
- **Day 1:** sections 1-4.
- **Day 2:** sections 5-8.
- **Day 3:** sections 9-10.

Sections 6 and 9 are the ones that could slip: section 6 decides the game size (full four streets or the pre-flop + flop fallback), and section 9 depends on compute.

### Scope cuts for the 2-3 day version

| Item | Full plan | 2-3 day version |
|---|---|---|
| Runs R | 10 | 5 for the Calling Station (headline curve), 3 for the other opponents |
| Test hands per point | ~1000 | ~400-500 |
| Tuning | alpha in {1,5,10,20}, MC samples in {200,500,1000} | one small check on 1-2 dev opponents; alpha = 5, MC ~ 200-300 unless it clearly fails |
| Game | 4 streets | 4 streets if speed allows, otherwise pre-flop and flop (V3 fallback) |
| Lecturer's suggestions (bucket count, hard-only vs hard+soft) | optional | future work; code keeps them as config switches |
| Extra diagnostics | model distance and learning-time winnings | model distance only |

Fewer runs and test hands mean wider confidence intervals; the report must say so. About 90k hands in total; at 0.1-0.5 s per hand on 12 cores this is roughly 1-2 hours of compute.

### Reference code (checking only)
No public repository implements the learned bucket-action table with hard/soft updates and branch-specific Expectimax, so the core is written from scratch. External libraries (pokerkit, MIT; deuces, no license stated) are used only as correctness oracles in a throwaway environment, never copied or added as dependencies, so the claim "all algorithms written by us" stays true.

---

## 11. Implementation log (sections 1-8 done, 2026-11-05)

Run everything: `python3 -m unittest discover -s tests -t .` (101 tests, ~1 min).
Pipeline check: `python3 -m experiments.run_experiments --dry-run` (tiny sizes, results/dryrun/, not committed).

| # | Section | Status | Key evidence |
|---|---|---|---|
| 1 | Cards + evaluator | done | 2,598,960 five-card category counts exact; 0 disagreements vs pokerkit on 20k pairs; 2.3M hands/s |
| 2 | Engine | done | 0 mismatches vs pokerkit fixed-limit on 3,000 random hands (after the cap convention below); chips conserved over 20k random hands |
| 3 | Buckets | done | river/turn equity exact vs brute force; pre-flop AA 0.854, 72o 0.347; ~20% per bucket per street |
| 4 | Models + opponents | done | P_true tables = V3 9.2/9.3 within 1 point of rounding; V3 river example 57.2/40.8/2 |
| 5 | Range + Monte Carlo | done | AKs vs QQ 0.46; raise -> stronger range; call range != raise range |
| 6 | Expectimax + agents | done | V3 Ace-King example: Fold 0, Call +6.56, Raise +8.12; ~0.1 s/hand cold, ~0.035 warm -> full 4-street game kept |
| 7 | Learning | done | V3 hard (0.331 -> 0.406 / 0.294) and soft (0.352/0.410/0.208/0.027/0.002) numbers; distance to P_true 0.19 -> 0.04 in 300 hands vs Station |
| 8 | Harness + stats + plots | done | dry run of both experiments end to end; 0-hands point equals the generic agent exactly |
| 9 | Tune, freeze, final runs | **not started** | |
| 10 | Report | not started | |

### Decisions taken during implementation (review these)
1. **Game numbers:** blinds 1/2, raise unit 2 on every street, max 4 raises per round, unlimited stacks.
2. **Raise cap counts the big blind** as the first pre-flop bet (casino rule: bet + 3 raises). pokerkit counts it differently; this is the only rules difference found.
3. **Situation key:** `earlier raise` = at least 2 raises this round (so pre-flop, the big blind facing a small-blind raise is in the "re-raise" situation).
4. **Minimax agent** uses P_default for hand reading and the minimum at opponent nodes.
5. **1% floor** is applied by raising small entries to 1% and renormalizing; V3's printed tables sometimes took the 1% from one action, so a few cells differ by 1 point (e.g. TAG VS 1/30/69 vs V3 1/29/70).
6. **Development opponents** blend the tight-player bluff factor (0.6) with x, like the other style numbers.
7. **Flop buckets** average 60 runouts seeded by the board (deterministic); turn and river are exact.
8. **Common random numbers:** in evaluation, the opponent's and the agent's random numbers are seeded by the deal index, so every agent and test point faces the same draws.
9. **Style check finding:** with VPIP as the tight/loose line, the Calling Station lands on the tight side (VPIP 0.53 vs P_default 0.56) because it rarely bets when checked to; by fold-to-bet (0.19 vs 0.23) it is loose. All four types are in the right box with fold-to-bet. Labels are never used by decisions. The design was not changed.
10. **Reference agent can lose to generic in small samples** (seen in the dry run); V3 already says it is not an upper bound.

11. **Bucket count is a parameter** (lecturer's suggestion): `num_buckets` in config.json (default 5). Bucket limits come from one stored grid of 1001 equity quantiles per street, so any count works without rebuilding. V3 gives tables only for 5 buckets, so for other counts every P_default / P_true number is linearly interpolated at the bucket's strength-quantile midpoint (V3's buckets sit at 0.1, 0.3, 0.5, 0.7, 0.9), and the "weak / medium-strong / very strong" adjustment rules apply by quantile (< 0.4, 0.4-0.8, >= 0.8). With 5 buckets everything is exactly V3. This interpolation rule is our addition.
12. **Hard-only vs hard+soft** (lecturer's suggestion): `learning_mode` in config.json (`hard_and_soft` default, or `hard_only`).

### Lecturer's comments - where they are handled
| Comment | Handled in |
|---|---|
| Hand strength is also important information | design: buckets drive hand reading and learning |
| Is the opponent fixed? | yes: read-only P_true, seeded, never adapts (tests) |
| Bucket count as a hyperparameter | `num_buckets` (decision 11, tests/test_bucket_count.py) |
| Does P_default depend on bet size? | no: one fixed raise size, so bet size never varies |
| Hard-only vs hard+soft | `learning_mode` (decision 12) |

### Estimated compute for section 9
Per learning run: 11 test points x 250 deals x 2 games + 1000 learning hands, about 5 minutes (evaluation boards repeat, so buckets are cached). 14 runs + 12 static-agent jobs on 12 cores: about 10-15 minutes.

---

## 12. Experiment run plan (section 9) - agreed 2026-11-05, not started

Principle: **two kinds of repetition**. (1) Same settings, different seeds = R runs; this measures luck and gives the
confidence intervals. (2) Different settings = sensitivity/robustness; settings are chosen on development opponents
only, frozen, and then every variation is run on the test opponents and **reported whatever it shows**. Nothing is
tuned on test opponents or test deals.

| Step | What | Size | Est. time (12 cores) |
|---|---|---|---|
| A | Timing check: one learning run at full per-hand cost, in parallel conditions | 1 run | ~2 min |
| B | Tuning on D1-D4, dev deals: alpha in {1, 5, 10, 20}; MC samples in {200, 300, 500} (smallest whose decisions are stable). Rule fixed in advance: highest mean chips/hand at 100, 300, 1000 hands over D1-D4; within noise -> larger alpha | 4 alphas x 4 dev opp x 3 runs | ~10-15 min |
| C | Freeze: write chosen values into config.json, record the config hash, commit; final scripts refuse to run on a different hash | - | - |
| D | **Experiments 1 + 2** (core): Nit, TAG, Station, LAG; **R = 10 runs each**; 250 evaluation deals x 2 seat-swapped games; test points 0, 100, ..., 1000 | 40 learning runs + 12 static-agent jobs | ~20-25 min |
| E | **Experiment 3 - number of buckets** (lecturer's suggestion): agent bucket count B in {2, 3, 4, 5, 6, 7, 8, 10}; opponent always plays its true V3 5-bucket P_true (only the agent's resolution changes); all four opponents; R = 5; test points 0, 100, 300, 1000; generic(B) and adaptive(B) per B, reference fixed | 8 B x 4 opp x 5 runs | ~40 min |
| F | Robustness (Station, all reported): hard-only updates (R = 10); independent replication of Exp 2 with a new seed root (R = 10) | 2 variants | ~10 min |

Total roughly 1.5 hours wall clock, run in the background.

### Experiment 3 details
- Question: how many buckets should the learning agent use? Too few loses detail, too many spreads 1,000 hands too thin.
- Opponent: fixed, V3's P_true with 5 buckets for every B (so the opponent is identical across B).
- Agent with B buckets: P_default interpolated to B (decision 11), P_learned starts from it.
- Graph 1: x = bucket count B, y = chips/hand of the adaptive agent after 1,000 hands (mean of runs, 95% CI); also the
  generic agent with B buckets and the reference line; one panel per opponent.
- Graph 2: learning curves (0/100/300/1000 hands) for each B on the Station.
- Reported number: best B per opponent and whether it differs significantly from B = 5 (paired bootstrap).
- Code needed first: each model carries its own bucket count (agent and opponent can differ); currently one global.

### Outputs (everything saved)
- `results/tuning/`: alpha / MC tables + chosen values.
- `results/final/`: Exp 1 + 2 per-deal chips for every run and test point, summary with Question A/B verdicts, figures.
- `results/buckets/`: Exp 3 per-deal chips, summary, the two graphs.
- `results/robustness/`: per variant curves + summaries.
- Every file stores the config hash, seeds and timestamp; every step's outcome is logged in this plan (section 11/13).

### To build before running
1. Per-model bucket count refactor (+ tests that agent B and opponent B can differ).
2. `experiments/tune.py` (step B), `experiments/exp3_buckets.py` (step E), variant runner (step F), freeze check (step C).
3. Dry runs of each at tiny sizes.

---

## 13. Watching / playing hands manually (added 2026-11-05)
- `python3 -m demos.play watch --agent adaptive --opponent nit --hands 5` - agent vs simulated opponent, Enter between
  hands; prints both players' cards and buckets (spectator view), and at each agent decision the EV of every action and
  the agent's belief about the opponent's bucket distribution. The adaptive agent learns as it plays.
- `python3 -m demos.play play --agent generic` - you vs an agent (f / c / r, q to quit); shows your bucket each street.
  Agents: minimax, generic, adaptive (learns from you). Options: `--seed`, `--mc` (Monte Carlo samples).

---

## 14. Experiment execution log

Scripts (all dry-run tested, 0542474): `experiments/timing.py` (A), `tune.py` (B), `freeze.py` (C),
`run_experiments.py` (D), `exp3_buckets.py` (E), `robustness.py` (F). Shared runner `experiments/jobs.py` saves every
job's raw result (per-deal chips, seeds, config hash, seconds) in `<out>/raw/<job>.json` as soon as it finishes and
skips finished jobs on restart. Logs in `results/logs/`. Final scripts refuse to run unless the config hash equals
`results/FROZEN.json`.

Code change for Exp 3: every opponent model carries its own bucket count (`model.num_buckets`), so the agent can use
B buckets while the opponent keeps V3's 5-bucket P_true. 105 tests pass.

| Step | Started | Result |
|---|---|---|
| A timing | 2026-11-05 | 12 parallel jobs on dev opponents: **0.064 s/hand under full load**. Estimates: B ~12 min, D ~28 min, E ~45 min, F ~14 min |
| B tuning | 2026-11-05 | **stopped by request** after 18 of 48 jobs; partial raw files kept in results/tuning/raw/ (not used yet). Nothing frozen, steps C-F not started |
| B tuning (resumed) | 2026-11-05 | finished (521 s for the remaining 30 jobs + MC check). Results in results/tuning/tuning.json. Logs: results/logs/tune_run2_resumed.log; the first run's console log was overwritten on resume, rebuilt from the raw files as tune_run1_stopped_RECONSTRUCTED.log (all 48 raw results are intact). From now on every run writes its own timestamped log |

**Tuning result (step B), dev opponents D1-D4 only:**
- alpha mean chips/hand: 1 -> 0.944, **5 -> 0.987 (best)**, 10 -> 0.956, 20 -> 0.985. Differences best - larger:
  vs 10 = +0.031 [-0.029, +0.086], vs 20 = +0.003 [-0.052, +0.063] -> both within noise -> rule picks **alpha = 20**.
  Performance is flat in alpha over this range.
- MC agreement with 3000-sample decisions (300 spots): 200 -> 87.7%, 300 -> 87.0%, 500 -> 93.7%. None reaches 95%;
  the code's fallback (largest candidate) gives **500**. This fallback was not written in the rule beforehand.
- Awaiting user decision before freezing (step C).
- Literature check (docs/literature_notes.md): refs [5] Hoehn 2005 and [2] Bayes' Bluff use weak priors (2-6 imaginary
  observations); [5] shows a strong prior (20) does clearly worse, especially when the prior is far from the opponent.
  Billings et al. 1999 used 500 simulation trials ("quite stable"; 500 vs 2000 small; 100 too noisy).

---

## 15. REDESIGN of the experiments to follow V3 exactly (2026-11-05) - supersedes section 12

Reason: re-reading V3 sections 9.4, 11.2, 16 and 17 showed the section-12 plan drifted from the design. Time is no
longer a constraint, so the 2-3 day scope cuts (section 10) are dropped. Earlier tuning results (section 14) are
discarded (they remain in git history, commit 7f3a919).

### Differences found and fixed
| V3 | Section 12 plan | Now |
|---|---|---|
| MC samples chosen from {200, 500, 1000} | {200, 300, 500} | {200, 500, 1000} |
| alpha and MC chosen in the same dev phase | alpha tuned at MC 300 | MC first, then alpha at the chosen MC |
| ~1,000 test hands per test point, chosen in development | 500 | 500 deals x 2 seats = 1,000 hands; dev reports the CI width this gives |
| R = 10 runs | 5 / 3 | 10 for every test opponent |
| Calling Station headline, others if time permits | all four, fewer runs | all four, R = 10 |
| Opponent check: 10,000 hands vs the GENERIC AGENT (9.4) | 2,000 vs a P_default bot | 10,000 vs the generic agent |
| Metrics 17.5: model error, decision agreement with reference, share of possible improvement, type identification, learning-time winnings | 2 of 5 | all 5 |
| Secondary E3-E8 (time permitting) | dropped | all included |
| Freeze: config committed and TAGGED | hash only | hash + git tag |

### Phase 1 - development (D1-D4, dev seeds only; tuning allowed here, nowhere else)
1. **Pre-check (V3 9.4):** each test type plays 10,000 hands vs the generic agent; VPIP and AF must fall in the right
   box of the V3 section 6 table (dividing lines = VPIP and AF of a P_default player, measured once). Uses only the
   opponent's own numbers. Reported whatever it shows.
2. **MC sample count** from {200, 500, 1000}: rule (fixed now) = smallest count whose decisions agree with
   3000-sample decisions in >= 95% of 300 dev spots; if none, the largest. Decision time per count is recorded.
3. **Evaluation size:** 500 deals x 2 seats (V3's 1,000 test hands). Record the 95% CI half-width of chips/hand of
   the generic agent vs D1-D4 for 250 / 500 / 1000 deals, for the report.
4. **alpha** from {1, 5, 10, 20} (V3 16 rule, verbatim): learning schedule vs D1-D4, 3 runs each, test points 100, 300,
   1000, dev deals; highest mean chips/hand over test points and opponents; if a larger alpha is within the noise
   (paired bootstrap 95% CI of the difference contains 0), take the larger one.
5. **Freeze:** alpha, MC, search depth, P_default, opponent tables, bucket data in config/ + data/; hash in
   results/FROZEN.json; commit + git tag `frozen-v1`. Final scripts refuse to run on another hash.

### Phase 2 - core experiments (test opponents Nit, TAG, Station, LAG; test seeds; frozen config)
- **Experiment 1** (Question A) and **Experiment 2** (Question B) exactly as V3 17.2-17.3: R = 10, test points 0, 100,
  ..., 1000, 500 test deals x 2 seats per point, frozen copies never learn, same deals for every agent.
- Metrics (V3 17.5): primary = chips/hand; diagnostics = model error (visit-weighted half-L1 to P_true), decision
  agreement with the reference agent (on the first 100 test deals of each test point), share of possible improvement
  (adaptive - generic) / (reference - generic) (only when the denominator's CI is above 0), type identification,
  winnings during learning per 100-hand block.
- Success criteria as V3 17.5 (already in config.json).

### Phase 3 - secondary experiments (V3 17.6 + lecturer + user), all reported whatever they show
| ID | Experiment | Setup |
|---|---|---|
| E3 | Opponent-type identification | from the Exp 2 learning hands: hands until the VPIP/AF box is correct (no extra games) |
| E4 | MC sample count | N = 100, 500, 1000, 5000 per decision: equity estimation error, decision time, decision stability |
| E5 | Expectimax depth | one step (no opponent reply; pot-odds EV) vs end of round (frozen config) vs deeper (into the next street, sampled cards); Station, R = 5 |
| E6 | Starting model | Exp 2 with the equal-probability model instead of P_default; all four, R = 5 |
| E7 | Sanity check | opponent plays exactly P_default: curve should stay flat and model error small; R = 10 |
| E8 | Style-switching opponent | Nit for 100 hands, then LAG (our reading of V3's "tight, then aggressive"); fading counts (count <- 0.98 count + new) vs no fading; R = 10 |
| L1 | Number of buckets (lecturer) | agent B in {2,3,4,5,6,7,8,10}, opponent fixed at V3's 5-bucket P_true; all four, R = 5, points 0/100/300/1000 |
| L2 | Hard-only vs hard+soft updates (lecturer) | Exp 2 with hard_only; all four, R = 10 |
| S1 | alpha sensitivity (user) | Exp 2 with each alpha in {1, 5, 10, 20} on the test opponents; all four, R = 5, points 0/100/300/1000 (the frozen alpha remains the one used for the core results) |
| S2 | Independent replication | Exp 1+2 with a new seed root (new learning hands and test deals); all four, R = 10 |

### Compute (rough, at ~0.1 s/hand under full load; refined after the MC choice)
Phase 1 ~30-40 min; Phase 2 ~1.5 h; Phase 3 ~5-7 h. Every job is saved separately and resumable; each run has its
own timestamped log in results/logs/. `--workers` can lower the load.

### Code to add
decision-agreement shadow evaluation; share of improvement; type identification tracking; equal-probability prior;
P_default opponent; switching opponent + fading counts; depth variants (one step, deeper); git tag at freeze;
timestamped logs; secondary-experiment runner; tests + dry runs for each.

### Implementation status (section 15)
- Code: `experiments/dev_phase.py` (phase 1: mc, precheck, evalsize, alpha), `freeze.py` (phase 1 step 5),
  `run_experiments.py` (phase 2, now with decision agreement, share of improvement, type identification),
  `secondary.py` (phase 3: e3-e8, l1, l2, s1, s2). Old `tune.py`, `exp3_buckets.py`, `robustness.py` removed.
- Library additions: fading counts, equal-probability prior, P_default / switching opponents (`OpponentSpec`),
  Expectimax depth variants (`one_step`, `round`, `next_street`), agent from saved counts, shadow evaluation.
- Every step and every experiment dry-run successfully; 115 tests pass.
- Logs: one timestamped file per run in results/logs/ (dry runs in the ignored results/dryrun_logs/).

### Phase 1 run log
| Step | Started | Result |
|---|---|---|
| 1 (mc, precheck, evalsize, alpha) | 2026-11-05 20:54 | running in the background, 12 workers (experiments/run_dev_phase.sh) |

**Phase 1 results so far (2026-11-05):**
- MC (dev, 300 spots): agreement with 3000-sample decisions 200 -> 90.7%, 500 -> 94.3%, 1000 -> 93.3%; none >= 95% ->
  rule fallback (largest) = **1000**. Seconds per decision 0.029 / 0.031 / 0.034 (3000: 0.046): MC is a small part of
  the cost.
- Pre-check (10,000 hands each vs the generic agent): dividing lines (P_default player) VPIP 0.727, AF 0.709.
  Nit 0.576/0.331 tight-passive; TAG 0.577/1.088 tight-aggressive; Station 0.781/0.261 loose-passive;
  LAG 0.774/0.907 loose-aggressive -> **all four in the right box** (the section-11 VPIP anomaly was an artefact of the
  earlier non-V3 procedure). Lines saved to data/type_lines.json.
- Evaluation size, generic agent vs D1-D4, 95% CI half-width of chips/hand: 250 deals ~0.50, 500 ~0.37, 1000 ~0.27.
  Proposed to the user: 1000 deals (V3 16 allows changing the number of test hands in development). Pending.
- alpha: running.
| 1 alpha (resumed) | 2026-11-05 21:25 | stopped at 40/48 by request (all 40 raw files valid); resumed with 8 workers; raw writes now atomic |

**Phase 1 complete (2026-11-05):**
- alpha (MC 1000, D1-D4, 3 runs, points 100/300/1000): 1 -> 0.953, 5 -> 1.002, 10 -> 1.008, **20 -> 1.010 (best)**.
  Best is also the largest -> rule gives **alpha = 20** (no tie-break needed). Flat for 5-20; only 1 is lower.
- Evaluation size: **1000 deals x 2 seats** (2,000 hands per test point), chosen in development (CI half-width ~0.27
  instead of ~0.37 at 500 deals; V3 16 lists the number of test hands as adjustable in development). Decided by
  Claude while the user was away, as recommended earlier.
- **Frozen:** alpha 20, MC 1000, test_deals 1000, R = 10 for every test opponent, decision agreement on 100 deals.
  Hash in results/FROZEN.json, git tag `frozen-v1`.

### Phase 2 + 3 run log (unattended, `experiments/run_all.sh 8`, 8 workers)
Order: core Exp 1+2, then e3, e7, e4, e6, e8, l2, s1, l1, s2, e5. Each finished step is committed automatically
("Results: <step> (OK|FAILED)"); progress lines in results/logs/run_all_progress.log.
| paused | 2026-11-05 22:01 | stopped by request during core Exp 1+2: 11 of 52 jobs saved (all valid, no partial files). Resume: `./experiments/run_all.sh 8` (skips finished jobs) |
| resumed | 2026-11-06 12:09 | `./experiments/run_all.sh 8` |

### CORE RESULTS - Experiments 1 + 2 (finished 2026-11-06 13:14, 65 min for the last 41 jobs)
Chips per hand on 1,000 test deals x 2 seats, R = 10 learning runs, 95% bootstrap CIs; adaptive = frozen after 1,000 hands.

| Opponent | minimax | generic | adaptive | reference | adaptive - generic (paired) | Q_A | 1000 - 0 hands | Q_B |
|---|---|---|---|---|---|---|---|---|
| Station | +0.33 | +0.67 | **+0.87** | +0.89 | **+0.20 [+0.07, +0.33]** | **yes** | **+0.20 [+0.07, +0.33]** | **yes** |
| Nit | +0.22 | +1.25 | +1.28 | +1.35 | +0.03 [-0.07, +0.13] | no | +0.03 [-0.07, +0.13] | no |
| TAG | +0.06 | +1.21 | +1.24 | +1.30 | +0.03 [-0.12, +0.18] | no | +0.03 [-0.12, +0.18] | no |
| LAG | +0.22 | +1.13 | +1.17 | +1.22 | +0.04 [-0.10, +0.18] | no | +0.04 [-0.10, +0.18] | no |

- vs worst-case/minimax the adaptive agent wins clearly everywhere (+0.54 to +1.18 chips/hand, all CIs above 0).
- **Station (pre-registered headline):** both questions YES. Most of the gain comes in the first 200 hands
  (0.67 -> 0.76 -> 0.85), then flat at the reference level; **share of possible improvement 0.92**.
- **Nit, TAG, LAG:** even the perfect-model reference is not significantly better than generic
  (reference - generic CIs include 0), i.e. P_default is already close enough for decisions, so there is little to
  gain; the adaptive agent sits between generic and reference, not significant. Reported as negative per the rules.
- Model error falls for every opponent (Station 0.19 -> 0.035, Nit 0.24 -> 0.056, TAG 0.19 -> 0.074, LAG 0.13 -> 0.065):
  the agent does learn the opponent; it only pays off in chips where the default model is badly wrong.
- Decision agreement with the reference rises: Station 0.79 -> 0.90, Nit 0.87 -> 0.91, TAG 0.88 -> 0.93, LAG 0.87 -> 0.88.
- E3 type identification: all four types correctly labelled at 1,000 hands in 10/10 runs; median ~20-30 hands for
  Nit/TAG, longer and more variable for Station and LAG (up to 310 / 540 hands).
- Figures: results/final/learning_curve_<opp>.png, results/final/exp1.png; secondary/e3/e3_type_identification.png.

### E7 sanity check (finished 13:40) - FOUND A SMALL BUILT-IN BIAS
- Opponent plays exactly P_default; R = 10. Chips/hand curve is flat as expected: 1.18 -> 1.15, gain 1000 - 0 hands
  -0.03 [-0.14, +0.07] (no change). PASS on chips.
- Model error starts at 0 (P_learned = P_default = truth) and settles at ~0.045 without shrinking -> V3: "otherwise
  learning has a built-in bias". Row-by-row (mean counts over 10 runs): the bias is in the "facing a re-raise"
  situation for strong hands: bucket S raise 0.33 -> 0.26, bucket VS raise 0.55 -> 0.39 (calls overestimated).
- Cause: decision 8 (section 11). Decisions taken AT the raise cap (raise impossible) are counted in the
  "earlier raise" row as fold/call; strong hands reach the cap often, so the row's raise share is pushed down.
  V3 11.1 says the earlier-raise row "is used with Raise removed" at the cap, which we also applied to counting.
- Not fixed now: the frozen run continues unchanged (changing code mid-run would mix two versions). Proposed
  follow-up, to be decided by the user: a documented post-hoc variant that does not count cap decisions (or counts
  them only in the fold/call ratio), rerun E7 + Exp 2 as an extra, clearly labelled experiment.

### E4 MC sample count (finished 13:41; 300 dev spots)
| N | mean abs equity error | 95th pct error | s / decision | same decision, 2 seeds | same decision as N=5000 |
|---|---|---|---|---|---|
| 100 | 0.034 | 0.094 | 0.009 | 78% | 87% |
| 500 | 0.015 | 0.044 | 0.011 | 90% | 93% |
| **1000 (frozen)** | 0.009 | 0.023 | 0.014 | 91% | 93% |
| 5000 | 0.0045 | 0.012 | 0.039 | 97% | 100% |
Error halves as N quadruples (1/sqrt(N)). Decisions stop changing much beyond 500; the ~7% remaining disagreement
is near-ties where both actions have almost the same EV. 1000 costs only ~30% more time than 500.

### E6 starting model (finished 14:30; R = 5; points 0/100/300/1000)
| Opponent | P_default prior: 0 -> 1000 hands | equal-probability prior: 0 -> 1000 | equal - P_default at 1000 |
|---|---|---|---|
| Station | 0.67 -> 0.87 | 0.14 -> 0.31 | -0.55 [-0.76, -0.36] |
| Nit | 1.25 -> 1.28 | 1.05 -> 1.04 | -0.23 [-0.41, -0.03] |
| TAG | 1.21 -> 1.22 | 0.89 -> 0.95 | -0.27 [-0.54, -0.02] |
| LAG | 1.13 -> 1.17 | 0.23 -> 0.58 | -0.60 [-0.85, -0.35] |
The equal-probability start is much worse everywhere and has not caught up after 1,000 hands (model error 0.09-0.16
vs 0.04-0.08), as V3 10.1 predicted: with no "stronger hands play stronger" knowledge, a raise says nothing about the
cards, so hand reading fails until enough data arrives; with alpha = 20 the weak prior is also slow to wash out.
P_default's single piece of poker knowledge is worth 0.2-0.6 chips/hand.

### Note: Mac sleep (2026-11-06 ~15:00-15:55)
E8's second wave ran ~3x longer than the first: pmset log shows the Mac went into Deep Idle sleep while the user was
away, freezing the jobs (no data lost - all finished results saved, running jobs simply paused). Fix: `caffeinate -i -s`
attached to the run_all.sh process (pid 45550) - prevents idle/system sleep on AC power until the run ends, then
stops by itself. Closing the lid can still force sleep. Job "seconds" for jobs that spanned the sleep include the
sleep time, so they are not valid timing measurements (E5 timing must be read with this in mind).

### E8 style-switching opponent (finished 16:09; Nit for 100 hands, then LAG; R = 10)
Chips/hand of the frozen copy vs the style the opponent plays at that test point (0, 50: Nit; from 100: LAG).
Flat lines vs LAG on E8's own test deals: generic 1.00, reference 1.05 (static jobs).
| hands | 0 | 50 | 100 | 120 | 150 | 200 | 300 | 500 | 1000 |
|---|---|---|---|---|---|---|---|---|---|
| no fading | 1.17 | 1.14 | 0.90 | 0.93 | 0.94 | 1.00 | 1.01 | 1.02 | 1.08 |
| fading 0.98 | 1.17 | 1.13 | 0.93 | 0.98 | 1.00 | 1.03 | 1.06 | 1.07 | 1.04 |
- Right after the switch the Nit-trained model is WORSE than not learning at all (0.90 vs generic 1.00 vs LAG): a
  wrong model costs chips. Both variants end at or above the reference (1.05), within noise.
- Fading recovers faster (model error at 120 hands 0.145 vs 0.184; chips ahead from 120 to 500 hands), but keeps only
  ~50 hands of memory, so it ends noisier (model error 0.103 vs 0.081 at 1000; chips 1.04 vs 1.08, difference -0.04
  [-0.14, +0.07], not significant). Classic adaptation-speed vs accuracy trade-off.

### L2 hard-only vs hard+soft updates (finished 18:28; R = 10; points 0..1000)
Determinism check: the hard+soft runs repeat the core runs with identical seeds and came out **bit-for-bit identical**
(chips per deal and learned counts) - the pipeline is fully reproducible.
| Opponent | hard+soft 0 -> 1000 | hard-only 0 -> 1000 | hard-only - hard+soft at 1000 | model error at 1000 (h+s / hard) |
|---|---|---|---|---|
| Station | 0.67 -> 0.87 | 0.67 -> 0.67 | -0.20 [-0.33, -0.08] | 0.035 / 0.068 |
| Nit | 1.25 -> 1.28 | 1.25 -> **0.87** | -0.42 [-0.55, -0.28] | 0.056 / 0.085 |
| TAG | 1.21 -> 1.24 | 1.21 -> **1.03** | -0.20 [-0.38, -0.03] | 0.074 / 0.128 |
| LAG | 1.13 -> 1.17 | 1.13 -> **0.84** | -0.32 [-0.52, -0.14] | 0.065 / 0.095 |
- Hard-only learning does not just learn less: it gets WORSE with more hands, falling below the generic agent
  (Nit 1.25 -> 0.87). Showdown hands are a biased sample: players who fold never show their cards, so hard-only
  never counts a fold. The fold probabilities only keep their prior pseudo-counts while calls/raises keep growing,
  so the model drifts to "this opponent never folds" and the agent stops bluffing / pays off too much.
- Soft updates are what make learning work here (V3 11.3: "Fold numbers are learned only through soft updates").
  Strong answer to the lecturer's question.

### S1 alpha sensitivity on the test opponents (finished 19:33; R = 5; points 0/100/300/1000)
Chips/hand at 100 / 300 / 1000 hands (0 hands = 0.67 / 1.25 / 1.21 / 1.13 for every alpha):
| Opponent | alpha 1 | alpha 5 | alpha 10 | alpha 20 (frozen) |
|---|---|---|---|---|
| Station | 0.76 / 0.83 / 0.82 | 0.82 / 0.85 / 0.87 | 0.78 / 0.84 / 0.87 | 0.78 / 0.88 / 0.87 |
| Nit | 1.26 / 1.25 / 1.30 | 1.28 / 1.29 / 1.31 | 1.28 / 1.23 / 1.30 | 1.28 / 1.26 / 1.28 |
| TAG | 1.21 / 1.23 / 1.28 | 1.24 / 1.26 / 1.26 | 1.25 / 1.28 / 1.28 | 1.26 / 1.32 / 1.22 |
| LAG | **0.96** / 1.01 / 1.07 | 1.14 / 1.07 / 1.13 | 1.09 / 1.14 / 1.13 | 1.13 / 1.16 / 1.17 |
- At 1000 hands no alpha differs significantly from another (all paired CIs vs alpha 1 contain 0): the conclusions
  of the core experiments do not depend on the frozen alpha.
- alpha = 1 is the one that hurts early: vs LAG it drops to 0.96 after 100 hands (below generic 1.13) - with almost
  no prior, a few noisy hands mislead the model. alpha 5-20 behave alike. Matches the dev-phase tuning (only alpha 1
  was clearly lower) and is consistent with [5]'s "weak prior" range for 200-hand matches, since our matches are
  longer (1000 hands).

### L1 number of buckets (finished 21:52; opponent always V3's 5-bucket P_true; R = 5; adaptive at 1000 hands)
| B | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 10 | reference |
|---|---|---|---|---|---|---|---|---|---|
| Station | 0.73 | 0.82 | 0.86 | 0.87 | **0.89** | 0.84 | 0.87 | 0.84 | 0.89 |
| Nit | 1.27 | 1.27 | **1.31** | 1.28 | 1.29 | 1.24 | 1.26 | 1.29 | 1.35 |
| TAG | 1.19 | 1.19 | 1.25 | 1.22 | 1.28 | 1.28 | **1.29** | 1.26 | 1.30 |
| LAG | 0.88 | 1.06 | 1.11 | **1.17** | 1.12 | 1.12 | 1.11 | 1.16 | 1.22 |
- No bucket count is significantly better than 5 for any opponent (all paired CIs vs B = 5 contain 0).
- Too few is clearly worse: B = 2 loses significantly vs Station (-0.14 [-0.24, -0.02]) and LAG (-0.29 [-0.46, -0.13]),
  B = 3 vs LAG (-0.12 [-0.23, -0.01]). Above 5, 1,000 hands spread too thin to help.
- Answer to the lecturer: at least 4-5 buckets are needed; 5 is a good choice; the best B per opponent (6, 4, 8, 5) is
  within noise of 5.
- Figures: results/secondary/l1/l1_bucket_count.png, l1_curves_<opp>.png.

### S2 independent replication (finished 23:13; new seed root: new learning hands AND new test deals; R = 10)
| Opponent | generic | adaptive | reference | adaptive - generic | Q_A | Q_B |
|---|---|---|---|---|---|---|
| Station | 0.79 | 0.80 | 0.82 | +0.01 [-0.15, +0.15] | no | no |
| Nit | 1.52 | 1.40 | 1.43 | -0.12 [-0.25, -0.00] | no | no |
| TAG | 1.44 | 1.61 | 1.65 | **+0.17 [+0.01, +0.33]** | yes | yes |
| LAG | 1.36 | 1.43 | 1.40 | +0.07 [-0.07, +0.23] | no | no |
- **The chip results do NOT replicate cleanly.** The headline Station gain (+0.20 in the core) is +0.01 here; TAG,
  not significant in the core, is significant here; Nit is slightly negative (borderline).
- The LEARNING itself replicates exactly: model error at 1000 hands Station 0.035 (core 0.035), Nit 0.057 (0.056),
  TAG 0.078 (0.074), LAG 0.062 (0.065); decision agreement with the reference rises the same way.
- Interpretation: the true chip effect of learning is small (about +0.0 to +0.2 chips/hand) and comparable to the
  noise of one 1,000-deal test set; each single test set's CI is honest but each one alone is a noisy estimate.
  Pooling both test sets (2,000 deals, paired): Station **+0.11 [+0.01, +0.20]**, TAG +0.10 [-0.00, +0.21],
  LAG +0.06 [-0.05, +0.16], Nit -0.04 [-0.12, +0.04].
- The core "share of possible improvement 0.92" (Station) should not be quoted as a robust number.
- Report wording: learning reliably improves the model of every opponent; it turns into a small chip gain that is
  significant for the Calling Station only when both test sets are pooled; the generic agent is already close to the
  perfect-model reference for these opponents with this decision engine.

### E5 search depth (finished 2026-11-07 03:47; adaptive = 5 frozen models from the core runs)
Compared on the SAME first 500 test deals (next_street was only run on 500 because of its cost):
| Opponent | one step | end of round (design) | next street | next - round | one step - round | s/hand (one / round / next) |
|---|---|---|---|---|---|---|
| Station | 0.55 | **0.82** | 0.69 | -0.12 [-0.35, +0.09] | -0.26 [-0.49, -0.03] | 0.08 / 0.03 / 4.5 |
| Nit | 0.65 | **1.25** | 1.19 | -0.06 [-0.27, +0.13] | -0.60 [-0.85, -0.33] | 0.01 / 0.02 / 3.9 |
| TAG | 0.25 | **1.17** | 0.96 | -0.21 [-0.53, +0.14] | -0.92 [-1.28, -0.57] | 0.01 / 0.02 / 3.8 |
| LAG | 0.85 | **1.31** | 0.93 | -0.38 [-0.74, -0.04] | -0.46 [-0.79, -0.17] | 0.01 / 0.05 / 4.2 |
- One step (pot odds, no opponent reply, no fold equity) is much worse everywhere: modelling the opponent's reply is
  where the value is.
- Searching into the next street is NOT better - never significantly better, significantly worse vs LAG - and ~100x
  slower (about 4 s per hand). Likely reason: only 6 sampled cards per chance node make its EV estimates noisy, and its
  leaf still ignores the betting after that street. The design's end-of-round depth is the best of the three.

---

## 16. FINAL RESULTS SUMMARY (all experiments finished 2026-11-07 03:47)

Setup: heads-up limit hold'em; 4 test opponents; frozen config alpha 20, MC 1000, 1,000 test deals x 2 seats,
R = 10 (tag `frozen-v1`). Everything reproducible (L2 re-ran 40 core runs bit-for-bit identically).

**Research question - does modelling the opponent help?**
1. vs worst-case/minimax: **yes, clearly**, every opponent (+0.5 to +1.2 chips/hand).
2. vs the generic (non-learning) Expectimax: **small gain**. Core run: Station +0.20 (significant), others n.s.;
   independent replication: TAG +0.17 (significant), Station +0.01. Pooled over both test sets: Station +0.11
   [+0.01, +0.20] (significant), TAG +0.10 [-0.00, +0.21], LAG +0.06, Nit -0.04 (n.s.).
3. Why small: the generic agent is already close to the perfect-model reference (reference - generic is only
   ~0.03-0.22 chips/hand), because P_default is a reasonable model of these opponents and the decision engine only
   searches to the end of the betting round.
**Does it learn?** Yes, robustly and reproducibly: model error to P_true falls for every opponent (e.g. Station
0.19 -> 0.035), decision agreement with the reference rises (Station 0.79 -> 0.90), and the opponent type is identified
in 10/10 runs (E3). Most learning happens in the first ~200 hands.

**Secondary findings**
- E4: 1000 MC samples is enough; error ~1/sqrt(N); decisions stable beyond ~500.
- E5: end-of-round depth (design) beats one step (much) and next street (no better, 100x slower).
- E6: P_default's "stronger hands play stronger" knowledge is worth 0.2-0.6 chips/hand over an equal-probability start.
- E7: no spurious learning when there is nothing to learn (flat curve), but a **small built-in bias**: decisions at
  the raise cap counted in the re-raise rows lower the strong-hand raise estimates (VS 0.55 -> 0.39).
- E8: a model learned on one style hurts after a style switch; fading (0.98) recovers faster but ends noisier.
- L1 (lecturer): >= 4-5 buckets needed; 2-3 significantly worse; nothing beats 5.
- L2 (lecturer): soft updates are essential - hard-only learning gets worse with more hands (never sees folds).
- S1: conclusions do not depend on alpha in 5-20; alpha 1 hurts early.
- S2: replication - learning replicates exactly; chip effects are small and noisy (see 2 above).

**Key finding - built-in learning bias at the raise cap (found by the E7 sanity check)**
- *Symptom.* In E7 the opponent plays exactly P_default, so the agent starts with the true model. Learning should only
  add noise that shrinks with more data. Instead the model error settles at ~0.045 and does not shrink: a systematic
  bias (V3 E7: "otherwise learning has a built-in bias").
- *Where.* Only in the "facing a re-raise" situation, strong hands (mean over 10 runs, after 1,000 hands):

  | Row | true (P_default) F / C / R | learned F / C / R |
  |---|---|---|
  | re-raise, Very Strong | 0.01 / 0.44 / **0.55** | 0.02 / 0.59 / **0.39** |
  | re-raise, Strong | 0.05 / 0.62 / **0.33** | 0.06 / 0.68 / **0.26** |

  The agent learns that strong hands re-raise less often than they really do.
- *Cause.* At most 4 raises per round (the big blind counts as the first pre-flop). Once the cap is reached the
  opponent can only fold or call, so a strong hand calls - a forced choice. That decision is counted in the same
  "earlier raise" row as the normal re-raise decisions, where raising was allowed. Strong hands reach the cap often
  (they keep raising), so these forced calls pile up and pull the row's raise share down (0.55 -> 0.39).
- *Origin.* V3 11.1: at the raise limit "the 'earlier raise' row is used with Raise removed". That is correct for
  PREDICTION (the model must know raise is impossible there) and our code does that. We also applied it to COUNTING
  (implementation decision 8, section 11) - a forced call is not evidence that the player prefers calling.
- *Impact.* Small: 2 of 25 rows; E7's chips stay flat; core conclusions unchanged. But the agent slightly underrates
  how strong a re-raising opponent is, for every opponent, and part of the remaining model error (e.g. TAG/LAG
  ~0.065-0.075) is this bias rather than lack of data.
- *Fix - tested in C1 (section 17).* Cap decisions are used only for the fold-vs-call split ('ratio'). E7: the re-raise
  rows now match the truth (VS raise 0.557 vs true 0.55; was 0.393) and the model error keeps shrinking
  (0.029 at 1,000 hands, was flat at 0.045). Exp 2: model error of TAG and LAG drops by about a third
  (0.074 -> 0.052, 0.065 -> 0.043); chips unchanged for every opponent (all differences n.s.). The bias was real,
  hurt model accuracy for aggressive opponents, and did not change any conclusion. Frozen results stay as reported.
- *Lesson for the report.* The sanity check did its job: a design rule that is correct for prediction silently
  biased estimation, and only an experiment with a known answer exposed it.

**Open items for the user**
1. ~~Cap-counting fix~~ - done (C1, section 17): fixes the bias, no change in conclusions.
2. Report writing (section 10 step 10).
3. Proposal comments: the lecturer's two suggestions (bucket count, hard vs soft) now have answers (L1, L2).

## 17. C1 - cap-corrected counting (post-hoc variant, requested by the user 2026-11-07)
- Code: `cap_counting` option in learning.update ('v3' = frozen default, 'ratio', 'skip'); `LearnedModel.cap_counts`
  holds fold/call decisions taken at the raise cap. 'ratio': the raise share is estimated only from decisions where
  raising was allowed; cap decisions only inform the fold/call split. With no cap data the table is exactly the old one.
- Verified: the frozen 'v3' path is bit-for-bit identical to commit 8317ee9 (old worktree vs new code, same schedule).
  Unit test: synthetic re-raise/VS data with forced cap calls -> 'v3' raise share < 0.35, 'ratio' 0.55 +- 0.02 (truth 0.55).
- Experiment `secondary c1`: E7 with 'ratio' and 'skip' (R = 10, same seeds as E7) and core Exp 2 with 'ratio'
  (4 opponents, R = 10, same seeds and test deals as the core) -> all differences are paired and caused only by the
  counting rule. Frozen results are not changed. Success criterion (stated before running): E7 model error with
  'ratio' shrinks toward 0 instead of settling at ~0.045, and the re-raise rows approach P_default.

### C1 results (finished 2026-11-07 14:48, 1h56m)
**E7 sanity check, opponent = P_default (R = 10, paired with the frozen E7):**
| counting | model error at 100 / 300 / 1000 hands | re-raise S (F/C/R) | re-raise VS (F/C/R) |
|---|---|---|---|
| truth (P_default) | 0 | 0.05 / 0.62 / 0.33 | 0.01 / 0.44 / 0.55 |
| v3 (frozen) | 0.043 / 0.045 / 0.043 (flat) | 0.055 / 0.684 / **0.262** | 0.015 / 0.592 / **0.393** |
| **ratio** | 0.038 / 0.037 / 0.029 (shrinking) | 0.048 / 0.628 / **0.324** | 0.008 / 0.435 / **0.557** |
| skip | 0.039 / 0.036 / 0.032 (shrinking) | 0.050 / 0.637 / **0.313** | 0.010 / 0.439 / **0.551** |
- **Success criterion met:** with the fix the re-raise rows match the truth (VS raise 0.557 vs 0.55) and the model error
  keeps shrinking with more data (remaining error = sampling noise). 'ratio' is slightly better than 'skip' (uses the
  cap decisions for the fold/call split). Chips unchanged (flat, as before).

**Exp 2 with 'ratio' vs the frozen core (same seeds and test deals; adaptive at 1000 hands):**
| Opponent | v3 | ratio | ratio - v3 | model error v3 -> ratio | agreement v3 -> ratio |
|---|---|---|---|---|---|
| Station | 0.87 | 0.88 | +0.01 [-0.05, +0.07] | 0.035 -> 0.036 | 0.897 -> 0.900 |
| Nit | 1.28 | 1.31 | +0.03 [-0.02, +0.07] | 0.056 -> 0.058 | 0.907 -> 0.908 |
| TAG | 1.24 | 1.28 | +0.05 [-0.04, +0.15] | **0.074 -> 0.052** | 0.926 -> 0.937 |
| LAG | 1.17 | 1.13 | -0.04 [-0.12, +0.04] | **0.065 -> 0.043** | 0.878 -> 0.883 |
- The fix makes the model of the aggressive opponents clearly more accurate (TAG -30%, LAG -34% model error; they
  reach the raise cap most often), but chips do not change significantly for any opponent. So the bias was real but
  did not affect the core conclusions.
- Recommendation for future work / the final version: use 'ratio' counting. The frozen results stay as reported.

## 18. GitHub (2026-11-07)
- Repo: https://github.com/hanysaada/PokerProject (remote `origin`), branch `main` + tag `frozen-v1`.
- Before the first push all 52 local commits were re-authored from the work email to
  Hany Saada <hany.saada@campus.technion.ac.il> (content, dates and tag unchanged; verified identical trees).
- PDFs (design doc, proposal, course handout) are not in the repo (*.pdf ignored). README.md added.
- Pushing is done by the user from their own terminal (personal access token; Code Defender pre-push hook runs).

## 19. Final report (2026-11-11)
- `docs/Adaptive_Poker_Agent_Final_Report_v6.pdf` (26 pages, LaTeX), written by Mohammad. Reviewed by Claude against the
  committed results: all checked numbers (tables 1-12, percentages, medians, ratios, power estimate, pooled CIs) agree.
  Minor suggestions listed in the review message (see conversation 2026-11-11). LaTeX source not yet in the repo.

## 20. Independent review and follow-up (2026-11-11)
- Review prompt `docs/review/REVIEW_PROMPT.md`; findings `docs/review/review_findings.md` (another agent; read-only,
  verified its claims by recomputing). Verdict: no critical issue, no wrong number, no leak, no result-changing bug;
  6 MAJOR wording/claim issues (C1 post-hoc wording, "replication confirmed", 0.54-1.18 includes learning, pooled
  analysis is exploratory, agreement ceiling, alpha=1 not significant), 13 MINOR, 6 CLARITY. Claude checked the key
  claims independently (generic - minimax 0.33-1.15; Q_B gain identical to adaptive - generic; L2 Station returns to
  0.67; C1 after freeze; config hash covers config+data only) - all correct.
- Done in the repo: `experiments/report_numbers.py` (every report number from raw; `results/report_numbers.txt`),
  `experiments/agreement_ceiling.py` + result (reference vs reference with another MC seed, first 100 test deals:
  Station 0.919, Nit 0.930, TAG 0.955, LAG 0.900 -> adaptive at 1000 hands reaches 97-98% of the ceiling),
  `requirements.txt` (numpy 2.2.6, matplotlib 3.10.3), README reproduction steps fixed, `run_all.sh` includes c1 and
  the ceiling, README/understanding report wording aligned with the review.
- Report corrections v6 -> v7 written as exact replacement text: `docs/review/report_corrections.md`. To apply them the
  LaTeX source is needed (only the PDF is in the workspace; no TeX installed).

## 21. Final report v7 (2026-11-11)
- `docs/Adaptive_Poker_Agent_Final_Report_v7.pdf` (27 pages) rebuilt in LaTeX (`docs/report_src/main.tex`, tectonic)
  by a subagent from the v6 PDF, with every correction of `docs/review/report_corrections.md` applied (M1-M6, m1-m11,
  m12 sentence, C1-C5, student IDs, a short "Response to the proposal feedback" paragraph). Figures are v6's own,
  cropped as vector PDFs (`figures/`), with hidden off-page v6 text stripped (`figures_clean/`, used by main.tex).
- Claude's check: all corrections present in the text; layout reviewed page by page; Table 3 restructured to two lines
  per opponent for the new Generic - worst-case column. The subagent had changed three adaptive CIs in Table 3 because
  report_numbers.py used bootstrap seed 0 where summary.json uses the test-point seed; v6's values were right, the
  script was fixed and the values restored.

## 22. Final report, simplified version (2026-12-08)
- `docs/Adaptive_Poker_Agent_Final_Report.pdf` (20 pages): rewritten by the authors in plainer language after the
  lecturer said v7 was too formal. Reviewed by Claude: all numbers match the results; nearly all review corrections
  kept; adds a "Project at a glance" page and an explicit answer list to the proposal feedback. Optional small
  wording points were reported (pooled result not marked exploratory on the glance page; E4 "small source of error";
  Nit replication described as "slightly negative" though just significant; "no differences" vs pokerkit; which SD
  is meant in 8.1). This is the submitted version; v7/v6 kept for reference.
