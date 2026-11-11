# Corrections for the final report (v6 → v7)

Source: the independent review (`review_findings.md`), checked against the raw results by Claude (2026-11-11). All new
numbers below come from `python3 -m experiments.report_numbers` (`results/report_numbers.txt`) and the new diagnostic
`results/secondary/agreement_ceiling/`. Quoted text is the current v6 wording; **→** is the replacement.

## Must fix

**M1 — C1 was added after the test results (§3.4, §7 intro)**
- §3.4: "None of these changes was made after seeing test results."
  → "None of these changes was made after seeing test results, except C1 (Section 7.2), which we added after the E7
  result."
- §7 intro: "We planned the additional experiments before the final runs. E3–E8 come from the design document,
  L1–L2 from the lecturer's suggestions, and S1, S2 and C1 were added by us."
  → "E3–E8 come from the design document, L1–L2 from the lecturer's suggestions, and S1 and S2 were added by us; all
  of these were planned before the final runs. C1 was added afterwards, because of the E7 result."

**M2 — the replication did not confirm the chip results (§1, Contribution 3)**
- "… and the results were confirmed by an independent repeat of the experiment."
  → "… and we repeated the whole experiment with new seeds: the learning measurements replicated, the chip gains did
  not."

**M3 — the 0.54–1.18 figure includes the learning gain (Abstract, §6.3 Summary, §9 Question A)**
- Abstract: "Predicting the opponent's replies with Expectimax beat the worst-case agent by 0.54–1.18 chips per hand."
  → "Predicting the opponent's replies with Expectimax, even with the untuned default model, beat the worst-case
  agent by 0.33–1.15 chips per hand (0.54–1.18 for the learning agent)."
- §6.3 Summary: "predicting the opponent's replies beats assuming the worst, clearly and consistently (+0.5 to +1.2
  chips/hand)." → "… (+0.33 to +1.15 chips/hand for the generic agent, +0.54 to +1.18 for the adaptive agent)."
- Table 3: add a column **Generic − worst-case**: Calling Station +0.33 [+0.09, +0.59], Nit +1.03 [+0.81, +1.25],
  TAG +1.15 [+0.91, +1.41], LAG +0.91 [+0.63, +1.21].
- §6.1 "Modeling the opponent versus assuming the worst": add "Most of this gap is due to the averaging rule itself:
  the generic agent, which uses the same Pdefault as the worst-case agent, already wins 0.33–1.15 more."

**M4 — the pooled analysis is exploratory (Abstract, §6.3, Table 6, §9)**
- Abstract: "Combining both test sets gives +0.11 [+0.01, +0.20] for the Calling Station and no significant gain
  against the other opponents."
  → "In an exploratory analysis that combines both test sets (not planned in advance), the gain is +0.11
  [+0.01, +0.20] for the Calling Station, a small and borderline result, and not significant against the others."
- §6.3, after the pooled numbers: add "We decided to pool the two test sets only after seeing the replication, so this
  is an exploratory analysis. The two test sets nearly disagree for the Calling Station (difference z ≈ 1.9), and the
  lower bound of the pooled interval is close to zero."
- Table 6 caption: "on both together (2,000 deals)" → "on both together (2,000 deals; exploratory, not planned in
  advance)". Same in Table 12.
- §9 Question A: "… and with both sets combined there is a small significant gain against the Calling Station only
  (+0.11 [+0.01, +0.20])." → "… and combining both sets (an exploratory analysis) gives a small, borderline gain
  against the Calling Station only (+0.11 [+0.01, +0.20])."

**M5 — agreement ceiling and Monte Carlo noise (§6.2/Table 5/Fig. 5, §7.3, §8.1 point 2)** — now measured
- New diagnostic: the reference agent evaluated against itself with a different Monte Carlo seed, on the same first
  100 test deals: **Calling Station 0.919, Nit 0.930, TAG 0.955, LAG 0.900.** This is the highest agreement any
  agent can reach with our measurement.
- §6.2 "Quality of the learned model", after the agreement sentence: add "Because the reference agent uses its own
  Monte Carlo seed, even a perfect model cannot agree 100%: the reference agent agrees with itself only 0.90–0.96 of
  the time (Table 5, last column). After 1,000 hands the adaptive agent reaches 97–98% of this ceiling."
- Table 5: add a column **Ceiling** = 0.919 / 0.930 / 0.955 / 0.900.
- §7.3 E4: "So Monte Carlo noise is only a small source of decision errors."
  → "Monte Carlo noise still changes about 9% of decisions between two seeds at N = 1,000; we believe these are
  mostly near-ties (not tested). The same noise limits the decision-agreement measure (Section 6.2)."
- §8.1 point 2: "many of the remaining differences are close decisions where both actions have similar value" →
  "the remaining differences are close to the ceiling set by Monte Carlo noise (0.90–0.96), and we believe most are
  near-ties (not tested)".

**M6 — "α = 1 hurts early" is not significant (§7.1, Table 7 S1 row)**
- §7.1: "Only α = 1 hurts early, because with almost no prior a few unlucky hands mislead the model."
  → "α = 1 has the lowest early values (for example 0.96 against the LAG after 100 hands, versus 1.13 for the generic
  agent), but no difference between α values is significant at any test point (5 runs)."
- Table 7 S1: "α = 1 hurts early (LAG 0.96 at 100 hands, generic 1.13)" → "α = 1 lowest early (LAG 0.96 at 100
  hands, generic 1.13), not significant".

## Smaller corrections

- **m1** (Abstract, §6.3 Summary, §9): "0.00–0.22 chips/hand" → "0.09–0.22 chips/hand in the main experiment
  (0.00–0.16 with both test sets combined)".
- **m2** (§8.2): "With 1,000 deals we can only detect differences of about 0.1–0.14 chips/hand" → "With 1,000 deals
  the confidence intervals of a difference are about ±0.10–0.14, so only effects of about 0.15–0.2 chips/hand can be
  detected reliably (80% power)". §8.1 point 3: "1.6–2.2 chips" → "1.6–2.2 chips (for the mean over the 10 runs;
  1.7–3.0 for a single run)".
- **m3** (Table 5 / §4.5): add footnote "At 0 hands no row has been visited, so the 0-hand error is an unweighted
  average. Weighted like the later points, it is 0.195 / 0.229 / 0.168 / 0.127, and the remaining share is
  18% / 24% / 44% / 52%." (Ordering and conclusions unchanged.)
- **m4** (§5 Development phase): "We chose three settings on the development opponents, each with a rule written down
  before running it." → "We chose three settings on the development opponents. Monte Carlo samples and α had rules
  written down before running; the number of test deals was raised from the planned 500 to 1,000 after seeing the
  development confidence-interval widths (development data only)."
- **m5** (§6.3, Summary): add "On the replication, learning was significantly *worse* than not learning against the
  Nit (−0.12 [−0.25, −0.00])."
- **m6** (§7.1 L2, Fig. 7 caption): "it got worse with more data" → "against the Nit, TAG and LAG it got worse with
  more data; against the Calling Station it rose briefly and returned to the generic level (0.67)". Fig. 7 caption:
  "it gets worse the more it learns" → "it gets worse the more it learns against three of the four opponents".
- **m7** (§7.1 E6): after "worth 0.2–0.6 chips/hand" add "(measured after 1,000 hands; E6 keeps α = 20, so the
  equal-probability prior also washes out slowly; at 0 hands the gap is 0.20–0.90)".
- **m8** (§6.2 Chips won): add "By construction, the agent at 0 hands is the generic agent, so this gain is the same
  number as adaptive − generic in Table 3; Questions A and B therefore rest on one comparison."
- **m9** (§5 or §6.2): add the V3 diagnostic "chips won during learning" — mean per hand over all 1,000 learning
  hands: Calling Station +0.99, Nit +1.17, TAG +1.41, LAG +1.14 (on the learning deals, one seat per hand, so noisier
  than the test results and not comparable with them; per-block values in `results/report_numbers.txt`).
- **m10** (§5): "The final configuration (Table 2) is saved with a hash and a git tag, and the final scripts refuse to
  run if it has changed." → "The configuration is hash-locked and the final scripts refuse to run if it changes; the
  code used for all locked experiments is git tag frozen-v1 (C1 later added an option that is off by default)."
- **m11** (§3.4): add "Two points were our own reading of the design: the E8 opponent switches from Nit to LAG (the
  design says 'tight, then aggressive'), and at the raise limit we applied the design's 'raise removed' rule to counting
  observations as well as to prediction (Section 7.2)."
- **m12/m13**: done in the repository (`experiments/report_numbers.py`, README reproduction steps,
  `requirements.txt`, `run_all.sh` now includes C1 and the ceiling). §9 last sentence: add "Every number in this
  report can be recomputed with `python3 -m experiments.report_numbers`."

## Clarity

- **C1** (§3.2 Eq. 2): replace `str(h, B)` by `str_s(h)` (strength of h on street s), so B only means the number of
  buckets.
- **C2** (§3.1, after Eq. 1): add "The big blind counts as the first raise pre-flop, so the big blind facing a
  small-blind raise is already in an 'earlier raise' situation (σ = 3 or 4). About a quarter to a third of all
  observed opponent decisions are in σ = 3."
- **C3** (§5 Fair comparisons): "the same cards and the same opponent choices" → "the same cards and the same random
  numbers for the opponent's choices (its actions can still differ when the agents' actions differ)".
- **C4** (§6 intro): "In the tables, intervals that do not include zero are in bold." → "In the tables, paired
  differences whose interval does not include zero are in bold."
- **C5** (§1 and §3.3): (a) §1 "The only clue about the opponent's cards is how the opponent bets" → "Besides the
  cards the agent can see (its own and the board) and the cards shown at showdowns, the main clue about the opponent's
  cards is how the opponent bets". (b) §3.3 add "Pdefault does not depend on the size of the bet, because limit poker
  has one bet size; it also ignores the pot size, except that the river is a separate situation." Optionally a short
  paragraph "Response to the proposal feedback" listing the five lecturer comments and where each is handled
  (fixed opponents → §3.3/E8, number of buckets → L1, hard vs soft → L2, bet size → §3.3, hand strength → §1/§3.2).
- **C6**: done (understanding report aligned).

## Also suggested (not in the review)
- Title page: add student IDs if the course expects them (the proposal had them).
- Make sure the lecturer can open the GitHub link (repository visibility) before submission.
