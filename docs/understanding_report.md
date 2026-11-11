# Adaptive Poker Agent — Understanding Report (first draft)

*Informal companion to the final report (updated 2026-11-11 after the independent review). For the two of us, not the final report. Written to explain what we built, what we tested, what we found, and what
it means, in plain words. All numbers come from the committed results (`results/`); the full technical log is
`PROJECT_PLAN.md` (sections 11–17).*

---

## 0. How to read the numbers

- **Main unit: average chips won per hand** by our agent against an opponent. Blinds are 1 / 2, one bet = 2 chips, so
  +0.10 chips/hand is a small edge, +1.0 a big one.
- **[low, high]** after a number is its **95% confidence interval**: the range the real value very likely lies in.
  If an interval for a *difference* is entirely above 0, the difference is **significant** (not luck).
- **Paired differences.** Two agents are always compared on **exactly the same cards and the same opponent random
  choices**. That cancels most of the card luck, so a paired difference can be significant even when the two agents'
  separate bars in a figure overlap a lot. The figures' error bars include the card luck; the tables' differences
  do not. Trust the differences.
- **"n.s."** = not significant.

---

## 1. The project on one page

**Question.** Can a poker agent that learns its opponent's habits beat agents that don't?
- **A:** after 1,000 hands, is the learning agent better than (a) a worst-case "minimax" agent and (b) an Expectimax
  agent that assumes a generic opponent?
- **B:** does it get better the more hands it watches?

**Short answer.**
1. Against the worst-case agent: **yes, by a lot** (adaptive − worst-case +0.5 to +1.2 chips/hand, every opponent).
   Most of that comes from predicting the opponent's replies at all: the generic agent, which uses the same untuned
   model as the worst-case agent and only averages instead of taking the minimum, already gains +0.33 to +1.15.
2. Against the generic agent: **only a small gain**. In the main test set it is significant only against the Calling
   Station (+0.20); the independent replication did **not** repeat it (+0.01). Combining both test sets — an
   exploratory analysis we decided on after seeing the replication — gives a small, borderline gain against the
   Calling Station (+0.11 [+0.01, +0.20]) and nothing significant against the others.
3. **The agent really does learn**: its model of every opponent gets steadily closer to the truth, its decisions
   become more like those of an agent that knows the truth, and it identifies the opponent's style.
4. **Why the chip gain is small:** the generic agent is already almost as good as an agent that knows the opponent's
   true strategy. There is little left to win with this decision engine against these opponents.

---

## 2. What we built (in simple terms)

### 2.1 The game
Heads-up (two players) limit Texas Hold'em: blinds 1/2, every bet or raise is 2 chips, at most 4 raises per betting
round (the big blind counts as the first pre-flop). Every hand starts with fresh stacks, so each hand is a separate
sample. The engine was checked against an external poker library (pokerkit): 0 mismatches in 3,000 random hands.

### 2.2 Hand-strength buckets
There are 1,326 possible two-card hands — far too many to learn about one by one from 1,000 hands. So each hand is put
in one of **5 buckets** (Very Weak, Weak, Medium, Strong, Very Strong) by its **equity**: its chance to beat a random
hand. Each bucket holds 20% of hands, and the bucket is recomputed on every street, because the board changes how strong
a hand is (A-K is Very Strong pre-flop but can be Medium on a 9-7-2 board).

### 2.3 The three opponent models
Each model is a table: *for each bucket and situation, how likely is fold / call / raise?* There are 5 situations
(nobody has bet; facing a bet; facing a re-raise; each of the last two on the river or not) → 25 rows.

| Model | What it is | Who knows it |
|---|---|---|
| **P_true** | the hidden strategy of the simulated opponent | only the simulator and the "reference" agent |
| **P_default** | a generic guess: "stronger hands fold less and bet more" | everyone; never changes |
| **P_learned** | our agent's estimate of this opponent | our agent; starts as P_default, updated after each hand |

### 2.4 How the agent learns (P_learned)
Every opponent decision is one observation. Learning = counting what the opponent did in each row, mixed with
P_default as a starting belief:

`P_learned = (alpha × P_default + counts) / (alpha + number of observations)`

alpha is "how many imaginary P_default hands we pretend we already saw" (we use 20).

- **Hard update:** cards shown at showdown → we know the real bucket → +1 to that row.
- **Soft update:** cards never shown (someone folded) → we don't know the bucket, so we spread the +1 over the buckets
  according to how likely each is, given everything the opponent did in the hand.

### 2.5 How the agent decides
1. **Hand reading:** keep a probability for each of the opponent's possible hands; after each action, hands that
   would make that action more often get more weight (Bayes' rule with P_learned).
2. **Monte Carlo:** estimate our chance of winning against that weighted range by simulating 1,000 random run-outs.
3. **Expectimax:** for each of our actions (fold / call / raise), look at the opponent's possible replies, weighted by
   P_learned, until the end of the current betting round; pick the action with the highest expected chips.
4. **Branch-specific ranges:** if the opponent *calls* our raise, their range is re-read as a "caller's range"; if they
   *re-raise*, as a "re-raiser's range". (Reusing the same win chance for all branches would overvalue raising.)

### 2.6 The four agents (identical except for the opponent model)
| Agent | At the opponent's turn it assumes… |
|---|---|
| **minimax** (worst case) | the opponent always picks the reply that is worst for us |
| **generic** | the opponent plays like P_default |
| **adaptive** (ours) | the opponent plays like P_learned (learned from watching) |
| **reference** | the opponent plays like P_true (it is told the truth — a yardstick, not a competitor) |

### 2.7 The opponents
Four fixed styles, from two style knobs: **Nit** (tight-passive), **TAG** (tight-aggressive), **Calling Station**
(loose-passive), **LAG** (loose-aggressive). They act randomly from their P_true table and never adapt. A check before
the experiments (10,000 hands each vs the generic agent) confirmed each lands in the right style box.

---

## 3. How we tested (why the numbers can be trusted)

- **Tuning only on separate "development" opponents** (D1–D4, styles in between the four test styles) and separate
  cards. Chosen there by rules written in advance: **alpha = 20**, **1,000 Monte Carlo samples**, **1,000 test deals**.
  Then the configuration was **frozen** (git tag `frozen-v1`) before any test opponent was played.
- **Same test deals for every agent**, and each deal is played **twice with seats and cards swapped**, so neither side
  gets luckier cards overall.
- **10 learning runs per opponent** with different learning cards; results averaged.
- **Learning curve:** after 0, 100, 200 … 1,000 learning hands we freeze a copy of the agent and test it on the
  same test deals. The frozen copy does not learn from the test hands.
- **Reproducibility:** one experiment re-ran 40 of the core learning runs; they came out **bit-for-bit identical**.
- **Replication (S2):** the whole core experiment was repeated with **new learning cards and new test deals**.

---

## 4. Main results — Experiments 1 and 2

### 4.1 First test set (core)
| Opponent | minimax | generic | **adaptive** | reference | adaptive − generic | learned more? (1,000 vs 0 hands) |
|---|---|---|---|---|---|---|
| Station | +0.33 | +0.67 | **+0.87** | +0.89 | **+0.20 [+0.07, +0.33]** | **yes**, +0.20 |
| Nit | +0.22 | +1.25 | +1.28 | +1.35 | +0.03 [−0.07, +0.13] | n.s. |
| TAG | +0.06 | +1.21 | +1.24 | +1.30 | +0.03 [−0.12, +0.18] | n.s. |
| LAG | +0.22 | +1.13 | +1.17 | +1.22 | +0.04 [−0.10, +0.18] | n.s. |

![Experiment 1](../results/final/exp1.png)

![Learning curve vs the Calling Station](../results/final/learning_curve_station.png)

Against the Station the agent improves within ~200 hands and then plays almost as well as the agent that knows the
truth.

### 4.2 Replication with new cards (S2) and both test sets together
| Opponent | adaptive − generic, test set 1 | test set 2 | **both together (2,000 deals)** |
|---|---|---|---|
| Station | +0.20 (significant) | +0.01 | **+0.11 [+0.01, +0.20]** — significant, but the lower bound is ~0 |
| Nit | +0.03 | **−0.12 [−0.25, −0.00]** — a significant *loss* (just) | −0.04 [−0.12, +0.04] |
| TAG | +0.03 | **+0.17 (significant)** | +0.10 [−0.00, +0.21] — borderline |
| LAG | +0.04 | +0.07 | +0.06 [−0.05, +0.16] |

**What this means:** the real gain from learning is **small (about 0 to +0.2 chips/hand)**, about the size of the
noise of one set of 1,000 test deals. So one test set alone can look better (Station in set 1) or worse than the
truth. Pooling was decided after seeing the replication, so it is exploratory, and the two test sets nearly
disagree for the Calling Station (difference z ≈ 1.9). Pooled, the Calling Station gain is small and borderline; the
others are not proven. Note also that the Question B gain (1,000 − 0 hands) is by construction the same number as
adaptive − generic, so it is one result, not two.

### 4.3 But the agent clearly learns
| Opponent | model error at 0 → 1,000 hands | same decision as the "knows-the-truth" agent |
|---|---|---|
| Station | 0.19 → 0.035 | 79% → 90% |
| Nit | 0.24 → 0.056 | 87% → 91% |
| TAG | 0.19 → 0.074 | 88% → 93% |
| LAG | 0.13 → 0.065 | 87% → 88% |

(model error = how far P_learned is from P_true; 0 = perfect, 1 = completely different.) These numbers came out
almost the same in the replication — the learning itself is very reliable.

**Ceiling of the agreement number.** The reference agent uses its own Monte Carlo random numbers, so even an agent
with the *perfect* model does not always pick the same action. We measured this (reference against itself, other
seed, same 100 test deals): **0.92 Station, 0.93 Nit, 0.96 TAG, 0.90 LAG**. So after 1,000 hands our agent is at
97–98% of the maximum possible agreement.

### 4.4 Why the chip gain is small
Even the reference agent, which is *told* the opponent's true strategy, beats the generic agent by only
+0.09 to +0.22 chips/hand in the main test set (0.00 to +0.16 with both test sets). If perfect knowledge is worth
so little, we should not expect learned knowledge to be worth much more (it can sometimes be, by chance or because the
engine is approximate — the reference agent is not a strict upper bound). Two reasons:
1. **P_default is already a decent guess** for these opponents. Its biggest mistake is against the Calling Station
   (it expects folds that never come) — exactly where learning helps most.
2. **The decision engine limits exploitation:** it only looks to the end of the current betting round, so even a
   perfect opponent model cannot be fully used.

---

## 5. Secondary experiments — one by one

Each one: **the question → what we did → what we found → what it means.**

### E3 — Can it tell what kind of player the opponent is?
- *Did:* label the opponent tight/loose and passive/aggressive from the hands seen so far (VPIP and aggression
  numbers), every 10 hands, during the 10 learning runs.
- *Found:* correct label at the end in **10/10 runs for all four**. Nit and TAG in ~20–30 hands; Station and LAG take
  longer and vary (some runs up to 300–540 hands).
- *Means:* style identification works; it's only a label, the agent's decisions don't use it.

![E3](../results/secondary/e3/e3_type_identification.png)

### E4 — How many Monte Carlo simulations are enough?
| simulations | win-chance error | time per decision | same decision as with 5,000 |
|---|---|---|---|
| 100 | 0.034 | 0.009 s | 87% |
| 500 | 0.015 | 0.011 s | 93% |
| **1,000 (used)** | 0.009 | 0.014 s | 93% |
| 5,000 | 0.0045 | 0.039 s | 100% |
- *Means:* error halves when simulations ×4; beyond ~500 decisions barely change (the rest are near-ties).
  1,000 is a good, cheap choice.

### E5 — Does thinking further ahead help?
Same 500 test deals, learned models from the core runs:
| Opponent | one step | **end of round (our design)** | next street |
|---|---|---|---|
| Station | 0.55 | **0.81** | 0.69 |
| Nit | 0.65 | **1.25** | 1.19 |
| TAG | 0.25 | **1.17** | 0.96 |
| LAG | 0.85 | **1.31** | 0.93 |
- *One step* (ignore the opponent's reply): much worse everywhere → modelling the reply is where the value is.
- *Next street* (also search the next card): never better, worse vs LAG, and ~100× slower (≈4 s per hand). Probably
  because it averages over only 6 sampled cards, which makes its estimates noisy.
- *Means:* our design's depth is the best of the three tested.

### E6 — Does the starting guess matter?
- *Did:* start learning from "every action equally likely" instead of P_default.
- *Found:* much worse for every opponent and still behind after 1,000 hands (−0.23 to −0.60 chips/hand).
- *Means:* P_default's single piece of poker knowledge ("stronger hands play stronger") is worth a lot — without it, a
  raise tells you nothing about the cards, so hand reading fails.

### E7 — Sanity check: nothing to learn → nothing should change
- *Did:* the opponent plays *exactly* P_default (the agent already knows the truth).
- *Found:* chips flat (good). **But the model error stopped at ~0.045 instead of shrinking → a hidden bias.**
- *Cause:* when the raise cap (4 raises) is reached, the opponent *can't* raise, so a strong hand is forced to call.
  We counted those forced calls in the normal "facing a re-raise" row. Strong hands hit the cap often, so the agent
  learned that strong hands re-raise less than they really do (Very Strong: learned 39% instead of the true 55%).
- *Fix tested (C1, below):* use cap decisions only for "fold vs call", not for "how often do they raise".

### C1 — The fix for the E7 bias (extra experiment)
| | model error at 1,000 hands (E7) | Very Strong re-raise rate (true 55%) |
|---|---|---|
| original counting | 0.043 (stuck) | 39% |
| **fixed counting** | **0.029 (still falling)** | **56%** |
- Rerunning Experiment 2 with the fix: the model of **TAG and LAG improves by about a third** (they hit the cap
  most), but **chips do not change** for any opponent.
- *Means:* the bias was real but did not change our conclusions. The sanity check did its job.

![C1 model error](../results/secondary/c1/c1_e7_model_error.png)

### E8 — What if the opponent changes style?
- *Did:* the opponent plays Nit for 100 hands, then switches to LAG. Compared normal learning with "fading" (old
  observations slowly count less, ×0.98 per hand).
- *Found:* right after the switch the Nit-trained agent is **worse than not learning at all** (0.90 vs 1.00).
  Fading recovers faster (ahead from hand 120 to 500) but remembers only ~50 hands, so it ends noisier
  (1.04 vs 1.08 at 1,000; n.s.).
- *Means:* a wrong model costs chips; there is a trade-off between adapting fast and estimating precisely.

![E8](../results/secondary/e8/e8_switching.png)

### L1 — How many buckets? (lecturer's question)
| buckets | 2 | 3 | 4 | **5** | 6 | 7 | 8 | 10 |
|---|---|---|---|---|---|---|---|---|
| Station | 0.73 | 0.82 | 0.86 | **0.87** | 0.89 | 0.84 | 0.87 | 0.84 |
| Nit | 1.27 | 1.27 | 1.31 | **1.28** | 1.29 | 1.24 | 1.26 | 1.29 |
| TAG | 1.19 | 1.19 | 1.25 | **1.22** | 1.28 | 1.28 | 1.29 | 1.26 |
| LAG | 0.88 | 1.06 | 1.11 | **1.17** | 1.12 | 1.12 | 1.11 | 1.16 |
- The opponent always plays the same (its true 5-bucket strategy); only the agent's number of buckets changes.
- *Found:* 2 buckets is significantly worse (Station, LAG), 3 worse vs LAG; **nothing is significantly better than 5.**
- *Means:* you need at least 4–5 buckets; with 1,000 hands more buckets spread the data too thin. 5 is a good choice.

![L1](../results/secondary/l1/l1_bucket_count.png)

### L2 — Do we need soft updates? (lecturer's question)
| Opponent | hard + soft, 0 → 1,000 hands | hard only, 0 → 1,000 hands |
|---|---|---|
| Station | 0.67 → 0.87 | 0.67 → 0.67 |
| Nit | 1.25 → 1.28 | 1.25 → **0.87** |
| TAG | 1.21 → 1.24 | 1.21 → **1.03** |
| LAG | 1.13 → 1.17 | 1.13 → **0.84** |
- *Found:* against the Nit, TAG and LAG, learning from shown cards only gets **worse the longer it learns** — below
  not learning at all. Against the Calling Station it rises briefly and returns to the generic level.
- *Why:* a player who folds never shows cards, so hard-only learning never records a single fold. The model drifts
  to "this opponent never folds", so the agent stops bluffing and pays off too much.
- *Means:* soft updates are essential. Clear answer for the lecturer.

![L2 vs Nit](../results/secondary/l2/l2_nit.png)

### S1 — Does alpha matter?
- *Did:* learning with alpha = 1, 5, 10, 20 against the four test opponents.
- *Found:* no difference between alpha values is significant, at any test point, for any opponent. alpha = 1 has
  the lowest early values (vs LAG 0.96 after 100 hands, against 1.13 for the generic agent), but with 5 runs that is
  not significant.
- *Means:* our conclusions don't depend on the alpha we froze.

### S2 — Same answer with new cards? (replication)
See section 4.2: the learning replicates almost exactly; the chip gains are small and change between test sets.

---

## 6. The take-away in five sentences
1. Predicting the opponent's replies is far better than assuming the worst (+0.33 to +1.15 chips/hand even with
   the untuned default model).
2. Our agent reliably learns each opponent's strategy, quickly (~200 hands) and reproducibly.
3. Turning that knowledge into extra chips over a sensible generic model is hard: the gain is small, it did not
   replicate on new test deals, and it is borderline even pooled — only against the Calling Station, the opponent the
   generic model gets most wrong.
4. The design choices hold up: 5 buckets, soft updates, P_default as the start, end-of-round search depth and
   1,000 simulations were each tested and none was beaten.
5. The sanity check found one real (small) bug in how we count forced decisions at the raise cap; fixing it improves
   the model but not the chips.

---

## 7. Honest limitations (to say in the final report)
- **Small effects vs noise:** one set of 1,000 test deals gives about ±0.1–0.15 on a paired difference; the learning gain is about that size.
- **The decision engine only searches to the end of the betting round**, which limits how much any opponent model can
  be exploited. The deeper version we tried (E5) was too noisy/slow to help.
- **Simplified game:** limit betting, fixed bet size, two players.
- **Opponents are simple and fixed:** they depend only on bucket and situation, and (except E8) never change.
- **One best-guess model**, not a full probability distribution over possible opponents (as in Bayes' Bluff).
- **Raise-cap counting bias** in the frozen version (found and fixed afterwards, section E7 / C1).

---

## 8. Things we decided ourselves (be ready to explain)
1. Game numbers: blinds 1/2, bet 2, max 4 raises per round, big blind counts as the first pre-flop raise.
2. "Facing a re-raise" = at least 2 raises this round.
3. The minimax agent reads hands with P_default (only its opponent-node rule differs).
4. Opponent rows are floored at 1% and renormalized (a few cells differ by 1 point from V3's printed tables).
5. Flop buckets use 60 sampled run-outs (turn and river are exact).
6. For bucket counts other than 5 (L1), the tables are interpolated from V3's 5-bucket values.
7. Monte Carlo choice: no candidate reached the 95% agreement rule → the rule's fallback (largest) = 1,000.
8. 1,000 test deals instead of the planned 500: decided after seeing the development CI widths (allowed by V3
   section 16, development data only), not by a rule written in advance.
9. E8 switching opponent read as "Nit, then LAG"; E5 next-street search used half the test deals (cost).
10. The raise-cap counting rule (frozen) and its later fix (C1).

---

## 9. Open questions for our review
- How do we present the replication result? (Decided after the independent review: report core and replication
  separately first; the pooled numbers only as a clearly labelled exploratory analysis.)
- Do we report the frozen results or the cap-fixed ones as the main version? (Suggestion: frozen as main, fix as a
  finding.)
- Do we want a "deeper search done properly" experiment (more sampled cards) as future work, or leave E5 as is?
- Which figures go into the final report? (Suggestion: Exp 1 bars, Station learning curve, L2, L1, E8.)

---

## 10. Where everything is
| What | Where |
|---|---|
| Design (source of truth) | `docs/AI_Poker_Design_Document_v3.pdf` |
| Plan + full technical log + all results tables | `PROJECT_PLAN.md` (sections 11–17) |
| Core results + figures | `results/final/` |
| Secondary experiments | `results/secondary/<id>/` (summary.json + figures; raw per-run files in `raw/`) |
| Development / tuning | `results/dev/` |
| Frozen configuration | `config/config.json`, `results/FROZEN.json`, git tag `frozen-v1` |
| Code | `pokerai/` (agent), `experiments/` (experiment scripts), `tests/` (120 tests) |
| Watch or play hands | `python3 -m demos.play watch --opponent nit` / `python3 -m demos.play play` |

### Mini glossary
- **Equity:** chance to win the hand (ties count half).
- **Range:** the set of hands the opponent might hold, with a probability for each.
- **Expectimax:** search that maximises at our turns and averages (by the model's probabilities) at the opponent's.
- **Minimax:** search that assumes the opponent always does what is worst for us.
- **VPIP / AF:** how often a player voluntarily puts chips in pre-flop / how aggressive they are (bets+raises ÷ calls).
- **Showdown:** the end of a hand where both players show their cards.
- **Raise cap:** the maximum number of raises in a betting round (4 here).
