# Independent review: Adaptive Poker Agent (final report v6)

Reviewer scripts used to recompute numbers are in `/tmp/rev/scripts/` (`core.py`, `models.py`, `c1.py`, `sec.py`,
`l1.py`, `paired.py`). They read only `results/**/raw/*.json` and call the project's own `pokerai.stats` bootstrap
(2,000 resamples, seed 0, the same as the project), so the CIs below are directly comparable with the report's.
Unit tests: `python3 -m unittest discover -s tests -t .` gives `Ran 120 tests ... OK`. Dry runs (core, e7, c1) were run
in a fresh `git clone` under `/tmp/rev/clone`, so the repository's own dry-run folders were not overwritten.

## 1. Verdict

The report can be submitted after some edits. It needs wording fixes, not new experiments. Every number I checked in
Tables 1, 3–12 and in the text matches the raw results to the printed precision. I found no information leak and no
code bug that would change a result. The problems are in how some results are described. Fix these first: (M1) the
report says twice that nothing was added or changed after seeing test results, but C1 was added after E7, which ran on
test-family deals; (M2) Contribution 3 says the independent repeat "confirmed" the results, but it did not confirm the
chip results; (M3) the abstract credits Expectimax itself with "0.54–1.18 chips/hand" over the worst-case agent, but
that figure includes the learning gain (the pure Expectimax-vs-minimax effect is 0.33–1.15); (M4) the pooled
"+0.11 [+0.01, +0.20]" headline is a post-hoc analysis and should be labelled as one. The remaining items are smaller
corrections and reproducibility gaps.

---

## 2. Findings (most severe first)

No CRITICAL findings: every main number I checked was correct.

### M1 — MAJOR — The report says nothing was added after seeing test results, but C1 was
- **Where:** §3.4 ("None of these changes was made after seeing test results. … Besides the design's planned
  experiments (E3–E8), we added L1 and L2 …, S1, S2 and C1."); §7 first sentence ("We planned the additional
  experiments before the final runs. … S1, S2 and C1 were added by us."). Both contradict §7.2 ("The fix (C1, after
  the main runs)").
- **What is wrong:** C1 was planned and coded after the E7 result. E7 itself ran on deals from the test seed family
  (`secondary.py:380` uses `["test", …, "p_default_player"]`). It is also the only change to code after the freeze.
- **Evidence:** `git log`: freeze `5fabb00` 2026-11-05 21:30; E7 results `158fa9c` 2026-11-06 13:40; C1 code `7f9c0fa`
  2026-11-07 12:51. PROJECT_PLAN §17 calls C1 a "post-hoc variant, requested by the user 2026-11-07".
  `git diff --stat frozen-v1 HEAD -- pokerai` shows `learning.py` and `models.py` changed.
- **Suggested fix:** In §3.4 write "None of these changes, except the post-hoc C1, was made after seeing test
  results". In §7 write "E3–E8, L1, L2, S1 and S2 were planned before the final runs; C1 was added afterwards because
  of the E7 result".
- **Confidence:** verified.

### M2 — MAJOR — Contribution 3 says the replication "confirmed" the results
- **Where:** §1, Contributions item 3 ("the results were confirmed by an independent repeat of the experiment").
- **What is wrong:** The replication confirmed the learning measurements (model error, agreement, type ID). It did
  **not** confirm the chip results. §6.3 itself says "The chip results are not repeated exactly". The headline
  Calling Station gain disappeared, TAG became significant, and Nit became significantly negative.
- **Evidence:** recomputed from `results/secondary/s2/raw`: Station adaptive−generic +0.008 [−0.146, +0.149];
  TAG +0.168 [+0.013, +0.328]; Nit −0.121 [−0.245, −0.002] (core: +0.203 [+0.069, +0.334], +0.030, +0.034).
- **Suggested fix:** "… and we repeated the full experiment with new seeds: the learning measurements replicated, the
  chip gains did not."
- **Confidence:** verified.

### M3 — MAJOR — "Predicting the opponent's replies beat the worst-case agent by 0.54–1.18" includes the learning gain
- **Where:** Abstract ("Predicting the opponent's replies with Expectimax beat the worst-case agent by 0.54–1.18
  chips per hand"); §6.3 Summary ("+0.5 to +1.2"); §9 Question A; README.
- **What is wrong:** 0.54–1.18 is *adaptive* − worst-case. The adaptive agent differs from the worst-case agent in two
  ways: the averaging rule and the learned model. The effect of "predicting replies" alone is *generic* − worst-case,
  because those two agents use the same P_default and differ only in avg vs. min. For the Calling Station that effect
  is 0.33, not 0.54.
- **Evidence (`core.py`, paired bootstrap):** generic − minimax, core: Station +0.334 [+0.086, +0.593], Nit +1.031,
  TAG +1.147, LAG +0.909. Replication: Station +0.514, Nit +1.288, TAG +1.345, LAG +1.123.
- **Suggested fix:** In the abstract, report generic − worst-case (0.33–1.15 core) as the value of Expectimax over the
  worst case. Optionally keep adaptive − worst-case as the Question A criterion in Table 3, and add a
  "Generic − worst-case" column there.
- **Confidence:** verified.

### M4 — MAJOR — The pooled analysis is post hoc and borderline, but the abstract and conclusion treat it as a finding
- **Where:** Abstract ("Combining both test sets gives +0.11 [+0.01, +0.20] for the Calling Station"); §6.3 Summary;
  §9 Question A; Table 6 / Table 12 "Pooled" columns; README.
- **What is wrong:** (a) Pooling the two test sets was not in the pre-registered plan. It was introduced after the
  replication was seen (commit `779884a`, PROJECT_PLAN §15 S2 notes). (b) The lower bound is +0.006, and four
  opponents were pooled with no multiplicity correction. (c) The core and replication Station estimates differ by
  0.195 chips/hand, z ≈ 1.93 (p ≈ 0.05). So the two test sets nearly disagree significantly, and that weakens the
  argument for simple pooling. Nit shows the same z ≈ 1.93.
- **Evidence:** I reproduced the pooled numbers exactly by stacking deals (run *i* of core next to run *i* of S2,
  `np.hstack`): Station +0.106 [+0.006, +0.204], TAG +0.099 [−0.004, +0.214], LAG +0.056 [−0.048, +0.163],
  Nit −0.043 [−0.122, +0.036]; reference−generic pooled +0.127 [+0.010, +0.240], +0.002, +0.156, +0.070. z computed
  from the printed CIs (SE = width/3.92).
- **Suggested fix:** Label the pooled result "exploratory (not pre-registered)" in the abstract, Table 6 and §9. Say
  that the lower bound is essentially zero, and report that the two test sets differ by z ≈ 1.9 for the Calling
  Station. A safer abstract sentence: "Pooling both test sets (an exploratory analysis) gives +0.11 [+0.01, +0.20],
  a small and borderline gain."
- **Confidence:** verified (numbers); the post-hoc status comes from the git history and plan.

### M5 — MAJOR — The decision-agreement metric has an unstated ceiling, and "Monte Carlo noise is only a small source of decision errors" is not supported
- **Where:** §7.3 E4 ("So Monte Carlo noise is only a small source of decision errors"); §6.2 / Table 5 / §8.1 point 2
  (agreement 0.79→0.90; "many of the remaining differences are close decisions").
- **What is wrong:** At the frozen N = 1,000, two Monte Carlo seeds give different decisions in 9% of spots, and 7% of
  decisions differ from N = 5,000. That is as large as the whole learning effect on agreement (+1 to +10 points).
  Also, the reference agent used for agreement has its own Monte Carlo seed (`harness.py:106`, `"shadow-mc"`). So even
  an adaptive agent with a perfect model would agree with it only about 91% of the time. The reported 0.88–0.93 at
  1,000 hands may therefore already be near the ceiling. The report never says this. It also never tests the
  statement that the remaining disagreements are near-ties.
- **Evidence:** `results/secondary/e4/summary.json`: N=1000 `decision_stability_two_seeds` 0.91,
  `agreement_with_N_max` 0.93; N=500 0.90 / 0.93. The dev phase (`results/dev/mc.json`) gives 1000-vs-3000 agreement
  of 0.933. The E4 spots are development spots, so the ceiling for test decisions is estimated, not measured.
- **Suggested fix:** State the ceiling of about 0.91 next to Table 5 / Fig. 5, or measure it directly (the reference
  agent against itself with a different MC seed on the same 100 deals). Change the E4 sentence to "about 9% of
  decisions change with the MC seed; we believe these are mostly near-ties (not tested)".
- **Confidence:** E4 numbers verified; the size of the ceiling on test decisions is suspected.

### M6 — MAJOR (low impact) — S1: "Only α = 1 hurts early" is not significant by the report's own criterion
- **Where:** §7.1 ("Only α = 1 hurts early, because with almost no prior a few unlucky hands mislead the model");
  Table 7 S1 row ("α = 1 hurts early (LAG 0.96 at 100 hands, generic 1.13)").
- **What is wrong:** No difference between α values is significant at any test point (100, 300 or 1,000 hands) for any
  opponent. The causal explanation was not tested.
- **Evidence (`sec.py`, `l1.py`):** LAG at 100 hands: α1 − α20 = −0.165 [−0.350, +0.019]; α1 − generic = −0.168
  [−0.378, +0.043]. I checked all 6 α pairs × 3 test points × 4 opponents and found no CI that excludes 0. (The
  code's `final_differences_vs_alpha_1` tests only vs α=1 at the last point. The report's broader statement "no value
  of α is significantly different from the others" at 1,000 hands is correct.)
- **Suggested fix:** "α = 1 has the lowest early values (e.g. LAG 0.96 vs 1.13 at 100 hands), but no difference
  between α values is significant (R = 5)."
- **Confidence:** verified.

### m1 — MINOR — "A perfect model gains only 0.00–0.22" mixes two analyses
- **Where:** Abstract, §6.3 Summary, §9 "What we learned".
- **What is wrong:** 0.00 is the pooled Nit value and 0.22 is the core Calling Station value. The ranges are 0.09–0.22
  for core, −0.10 to +0.21 for replication, and 0.00–0.16 for pooled.
- **Evidence:** `core.py`: core ref−generic +0.221/+0.102/+0.099/+0.094; S2 +0.033/−0.097/+0.213/+0.045; pooled
  +0.127/+0.002/+0.156/+0.070.
- **Suggested fix:** Use one analysis consistently, e.g. "0.09–0.22 in the main experiment (0.00–0.16 pooled)".
- **Confidence:** verified.

### m2 — MINOR — The two sections disagree on the smallest detectable effect
- **Where:** §8.1 point 3 ("could reliably detect only effects of about 0.15–0.2 chips/hand") vs §8.2 ("With 1,000
  deals we can only detect differences of about 0.1–0.14 chips/hand").
- **What is wrong:** 0.10–0.14 is the CI half-width, not the detectable effect. At 80% power the minimum detectable
  effect is about 2.8·SD/√1000.
- **Evidence:** SD of per-deal (mean-of-runs adaptive − generic), core: 1.58 (Nit) to 2.20 (TAG/LAG), from `core.py`.
  This gives 0.14–0.19. Note that §8.1 reports this SD as "1.6–2.2" without saying it is the mean over 10 runs; a
  single run's difference SD is 1.9–3.0.
- **Suggested fix:** In §8.2 use "about 0.15–0.2 at 80% power (CI half-widths ±0.10–0.14)", and say which SD is meant.
- **Confidence:** verified.

### m3 — MINOR — The 0-hand model error uses a different metric from later points
- **Where:** §4.5, Table 5, §6.2 ("19% / 23% / 40% / 50% remaining", "58% in the first 100 hands"); acknowledged in §8.2.
- **What is wrong:** The 0-hand value is an unweighted mean over 25 rows (`harness.py:203`, weights `None` when no
  visits). Later points are visit-weighted, so "remaining %" compares two different metrics.
- **Evidence (`models.py`):** TV(P_default, P_true) weighted by the 1,000-hand visit counts: Station 0.195, Nit 0.229,
  TAG 0.168, LAG 0.127 (unweighted 0.189 / 0.242 / 0.185 / 0.131). Remaining share then becomes 18% / 24% / 44% / 52%.
  The ordering and conclusions do not change (the Nit is still furthest from P_default).
- **Suggested fix:** Use the visit-weighted 0-hand error (weights from the final counts) in Table 5, or footnote both values.
- **Confidence:** verified.

### m4 — MINOR — The number of test deals had no rule written in advance
- **Where:** §5 Development phase ("We chose three settings …, each with a rule written down before running it … we chose 1,000").
- **What is wrong:** The pre-written plan fixed 500 deals and said the CI widths are reported "not used to tune". The
  change to 1,000 was made at freeze time with `--test-deals 1000`. It used only development data, so there is no test
  leak, but the sentence is inaccurate.
- **Evidence:** `results/dev/evalsize.json`: `"chosen_deals": 500`, note "widths are reported, not used to tune";
  `results/FROZEN.json` `test_deals_reason`; PROJECT_PLAN §15 ("Decided by Claude while the user was away").
- **Suggested fix:** "Monte Carlo samples and α had rules fixed in advance; the number of test deals was raised from
  the planned 500 to 1,000 after seeing the development CI widths."
- **Confidence:** verified.

### m5 — MINOR — A significant negative result is described differently from the positive ones
- **Where:** §6.3 ("The Nit difference is slightly negative, with an upper limit just below zero"); §6.3 Summary and §9
  mention only significant gains.
- **What is wrong:** By the report's own criterion, Nit adaptive − generic in S2 (−0.121 [−0.245, −0.002]) is a
  significant loss from learning (Table 6 even prints it in bold).
- **Suggested fix:** Say so explicitly: "on the replication, learning was significantly worse than not learning
  against the Nit".
- **Confidence:** verified.

### m6 — MINOR — L2: "gets worse the more it learns" is not true for the Calling Station
- **Where:** §7.1 L2 ("it got worse with more data"); Fig. 7 caption.
- **Evidence (`sec.py`):** hard-only curve against the Calling Station: 0.67, 0.75, 0.73, … 0.67 (back to its start, not
  below it). Nit 1.25→0.87, TAG 1.20→1.03, LAG 1.13→0.84.
- **Suggested fix:** "… for the Nit, TAG and LAG; against the Calling Station it rose briefly and returned to the
  generic level."
- **Confidence:** verified.

### m7 — MINOR — The E6 effect is measured with a strong uniform prior (α = 20), so the "0.2–0.6" figure mixes two things
- **Where:** §7.1 ("The single piece of knowledge in P_default … is worth 0.2–0.6 chips/hand"); Abstract.
- **What is wrong:** The equal-probability start keeps α = 20 pseudo-counts of a uniform table. The 1,000-hand gap
  therefore mixes "no poker knowledge" with "a strong wrong prior that washes out slowly". At 0 hands the gap is
  0.20–0.90.
- **Evidence (`sec.py`):** 0-hand values: P_default 0.67 / 1.25 / 1.21 / 1.13 vs equal 0.14 / 1.05 / 0.89 / 0.23.
- **Suggested fix:** Say at which point the 0.2–0.6 is measured, and that E6 kept α = 20.
- **Confidence:** verified.

### m8 — MINOR — Question B repeats the Question A test
- **Where:** Table 3 (Adaptive − generic) and Table 4 (Gain 1000 − 0); §1 criteria.
- **What is wrong:** The 0-hand agent is identical to the generic agent deal by deal (verified for all 40 core runs and
  40 S2 runs). So the Question B statistic is exactly the Question A adaptive − generic statistic (+0.20 [+0.07, +0.33]
  in both tables). A grader may count two independent "yes" answers when there is one.
- **Suggested fix:** One sentence in §6.2: "By construction this equals adaptive − generic in Table 3."
- **Confidence:** verified.

### m9 — MINOR — A V3 diagnostic is missing: winnings during learning
- **Where:** V3 §17.4/17.5 ("Winnings during learning are still reported as a diagnostic"). The report explains why
  they are not the primary measure (§5) but never reports them.
- **Evidence:** They are computed: `results/final/summary.json` → `exp2.<opp>.learning_block_chips_mean`
  (e.g. Station 1.133, 1.096, …, 0.910).
- **Suggested fix:** Add one line or a small table, or state that the diagnostic was dropped.
- **Confidence:** verified.

### m10 — MINOR — The freeze locks the configuration, not the code
- **Where:** §5 ("saved with a hash and a git tag, and the final scripts refuse to run if it has changed"); §9 (repo,
  tag `frozen-v1`).
- **What is wrong:** `config_hash` (`experiments/harness.py:41-51`) hashes only config/ and data/. The code at HEAD
  differs from `frozen-v1` (`pokerai/learning.py`, `pokerai/models.py`, `experiments/secondary.py`, `harness.py`,
  `jobs.py`). I verified that every frozen result was committed before the only code change (`7f9c0fa`), and the
  authors report a bit-identical check of the frozen path (PROJECT_PLAN §17). So the results are fine, but the
  sentence overstates what is locked.
- **Suggested fix:** "The configuration is hash-locked; the code used for all locked experiments is tag `frozen-v1`
  (C1 added an option afterwards that is off by default)."
- **Confidence:** verified.

### m11 — MINOR — Undocumented reading of the design: E8 opponent and raise-limit counting
- **Where:** §7.4 E8; §3.4 ("Decisions at the raise limit were counted as the design said").
- **What is wrong:** (a) V3 E8 says "Tight for 100 hands, then aggressive". The implementation switches Nit → LAG,
  which changes both axes (tight→loose and passive→aggressive). PROJECT_PLAN §15 calls this "our reading"; the report
  does not. (b) V3 §11.1 says only that at the limit "the 'earlier raise' row is used with Raise removed", with no
  rule for counting. PROJECT_PLAN §16 says "We also applied it to COUNTING", so the counting rule was the
  implementers' extension and the design did not specify it.
- **Suggested fix:** Note both interpretations in §3.4.
- **Confidence:** verified.

### m12 — MINOR (reproducibility) — Several report numbers have no committed script
- **Where:** Table 6 and Table 12 "Pooled" columns; Table 11 (E5); §8.1 point 3 (SDs, power) and point 2 (27–52%
  differing deals); S1 significance statements.
- **What is wrong:** `secondary.e5` saves per-depth CIs on *different* deal counts. For example "round" is 0.866 on
  1,000 deals, while the report's 0.81 is on the first 500. No code computes the paired differences on the first 500
  deals, the pooled CIs, or the power numbers.
- **Evidence:** I recomputed all of them with ad-hoc scripts and they match the report exactly. E5 first 500 deals:
  Station 0.555 / 0.815 / 0.693, one−round −0.260 [−0.490, −0.027], next−round −0.122 [−0.347, +0.092]; LAG
  next−round −0.380 [−0.739, −0.039]. Also: 27% / 52% differing deals, SD 3.70–4.55, 0.81–0.93 run means.
- **Suggested fix:** Commit a small `experiments/report_numbers.py` that prints every number used in the report from
  `results/**/raw`.
- **Confidence:** verified.

### m13 — MINOR (reproducibility) — The README reproduction steps are incomplete
- **Where:** README "Reproduce the experiments".
- **What is wrong:** (a) `python3 -m experiments.dev_phase mc` runs only one of four required steps (`mc`, `precheck`,
  `evalsize`, `alpha`; `dev_phase.py:212`), and `run_dev_phase.sh` is not mentioned. (b) There are order dependencies:
  `e3`, `e5` and `c1` read `results/final/raw`, and `c1` reads `results/secondary/e7/raw`. These are undocumented, and
  `run_all.sh` does not run `c1`. (c) `run_all.sh` runs `git add -A results PROJECT_PLAN.md && git commit` after every
  step, which creates commits in the reproducer's clone. (d) No pinned versions (this check used numpy 2.2.6 /
  matplotlib 3.10.3). The bit-for-bit claim depends on numpy's Generator algorithms (e.g. `choice(p=…)`). (e) The
  design document and proposal PDFs are ignored by `.gitignore` (`*.pdf`), so GitHub readers cannot see the
  specification. The LaTeX source of the report is not in the repo.
- **Positive:** in a fresh clone the core, e7 and c1 dry runs completed with exit code 0, and `require_frozen` accepts
  the committed config (hash `125920cb3849`).
- **Suggested fix:** List all four dev steps (or `./experiments/run_dev_phase.sh`), the order core → e3…e5 → e7 → c1,
  add `c1` to `run_all.sh` (or document it), add `requirements.txt` with versions, and mention the auto-commit.
- **Confidence:** verified.

### C1 — CLARITY — The symbol B means two things in Eq. (2)
- **Where:** §3.2 Eq. (2): `k_B(h) = max{ j ≤ B : str(h, B) ≥ Q_s((j−1)/B) }`.
- **What is wrong:** B is the number of buckets (in k_B, j ≤ B, (j−1)/B) and also the board (str(h, B)). §4 uses B_t
  for the board.
- **Suggested fix:** Use `str(h, \mathcal{B}_s)` or `str_s(h)` for the strength.
- **Confidence:** verified (rendered page 6).

### C2 — CLARITY — The pre-flop situation rule is not explained, and it puts a large share of decisions into the "re-raise" rows
- **Where:** §3.1 Eq. (1) and the text "split by whether there was already a raise this round".
- **What is wrong:** The big blind counts as a raise, so the big blind facing a small-blind raise is in the
  "earlier raise" row (PROJECT_PLAN §11 decision 3). A reader would not guess this. It matters for reading Table 10,
  the raise-limit error, and the "re-raise" rows. Situation σ=3 (earlier raise, not river) holds 24–37% of all observed
  opponent decisions.
- **Evidence (`models.py`):** visit share by situation in the final counts: Station [0.31, 0.35, 0.09, 0.24, 0.01];
  TAG [0.21, 0.36, 0.04, 0.37, 0.02].
- **Suggested fix:** Add one sentence after Eq. (1).
- **Confidence:** verified.

### C3 — CLARITY — "Same opponent choices" overstates the common random numbers
- **Where:** §5 Fair comparisons ("all agents … face exactly the same cards and the same opponent choices").
- **What is wrong:** The opponent's random number stream is reseeded per deal and game (`harness.py:107`). Its choices
  still differ once the agent's actions differ, because the opponent then faces a different situation.
- **Suggested fix:** "… the same cards and the same random numbers for the opponent's choices".
- **Confidence:** verified (code).

### C4 — CLARITY — The bold convention is not applied consistently
- **Where:** §6 says "intervals that do not include zero are in bold". In Table 3 top, Table 6 left and Table 11, the
  single-agent CIs that exclude zero are not bold.
- **Suggested fix:** "Paired differences whose interval does not include zero are in bold."
- **Confidence:** verified (rendered page 13).

### C5 — CLARITY — Two lecturer comments are not clearly answered in the report
- **Where:** Proposal-2 annotations vs. §1 and §3.
- **What is wrong:** (a) The lecturer's note "Another important information – the strength of his hand" sits next to
  the proposal sentence "The only clue is how the opponent bets". The final report §1 keeps essentially the same
  sentence ("The only clue about the opponent's cards is how the opponent bets"). It could mention that our own cards,
  the board (card removal) and showdowns also inform the range. (b) The question "are P_default probabilities fixed or
  do they depend on the size of the bet?" is answered only implicitly ("one raise size"). The pot, and so the pot
  odds, still grows across streets, and P_default ignores this except for the river flag.
- **Suggested fix:** One sentence each, in §1 and §3.3, or a short "Response to proposal feedback" paragraph listing
  all five comments with where each is handled (fixed opponents → §3.3/E8, buckets → L1, hard vs. soft → L2, bet size,
  hand strength).
- **Confidence:** (a) suspected (it depends on what the lecturer meant), (b) verified.

### C6 — CLARITY — The understanding report differs from the final report in a few places
- **Where:** `docs/understanding_report.md`.
- **What is wrong:** Line 192: E5 Station "round" 0.82, but the final report says 0.81 (first-500 value 0.815). Line 136
  calls Nit S2 −0.12 "borderline", while the final report bolds it as significant. Line 157 says "learned knowledge
  cannot be worth more" than perfect knowledge. That contradicts the report's own point that the reference agent is
  not an upper bound, and S2 LAG adaptive is 1.43 vs reference 1.40.
- **Suggested fix:** Align it with the final report, or state that it is an informal earlier draft.
- **Confidence:** verified.

---

## 3. What I checked and found correct

- **All main tables reproduce from `raw/`** at the printed precision, using the project bootstrap:
  - Table 3: all 16 agent CIs and 16 differences.
  - Table 4: curve points and gains.
  - Table 5: errors, the remaining %, agreement at 0 and 1,000; the "58% in the first 100 hands".
  - Table 6: S2 means, core / replication / pooled CIs.
  - Table 8: L2 and E6 means, differences and errors; the "1.5–1.9×" and "1.6–2.4×" ratios.
  - Table 9 (S1); Table 10 (E7/C1 errors and re-raise rows); Table 11 (E5, on the first 500 deals, incl. s/hand).
  - Table 12; L1 values, the best B per opponent, and the B = 2 and B = 3 differences.
  - E3 medians and maxima (20 / 20 / 80 / 60; up to 310 and 540); E4 errors (0.034 / 0.015 / 0.009 / 0.0045).
  - E8 (0.90 vs 1.00; errors 0.145 / 0.184, 0.103 / 0.081; −0.04 [−0.14, +0.07]).
  - C1 Exp 2 (ratio − v3 −0.04 to +0.05; TAG 0.074→0.052, LAG 0.065→0.043).
  - Dev-phase values (MC 90.7 / 94.3 / 93.3%; α means 0.953 / 1.002 / 1.008 / 1.010; CI half-widths 0.50 / 0.37 / 0.27).
- **Text numbers:**
  - Run means 0.81–0.93; deal SD 3.7–4.5; difference SD 1.6–2.2 (mean over runs); 27% / 52% differing deals.
  - Power: n ≈ 3,100 for 0.1 and 12,500 for 0.05 with SD 2.0.
  - Share 0.92; the ratios 14 / 30 / 6 in §4.2.
  - Worked examples: §4.1 (0.17, 0.65, 0.18) and Fig. 2 (+6.56, +8.12, +0.72, −7.8; > +10.5 with the stale equity).
  - MC bound 0.016; evaluator speed (2.40M 7-card hands/s here).
- **Table 1** matches `p_true()` / `load_p_default()` exactly.
- **Claims in §4.5, §3.4 and §7.1:**
  - The 0-hand point equals the generic agent deal by deal in all 40 core and 40 S2 runs.
  - The L2 hard+soft arm and the S1 α=20 arm are bit-identical to the core runs.
  - The E5 "round" adaptive results equal the core frozen models.
- **The C1 model-error drop is not caused by the weighting.** Re-weighting the 'ratio' errors with weights that
  include the raise-limit decisions gives the same 0.052 / 0.043 (TAG / LAG) and 0.029 (E7).
- **No information leak:**
  - `HandRecord.opp_hole` is set only at showdown (`match.py:42`).
  - Soft weights use the pre-hand model and the public history only.
  - P_true reaches only `SimOpponent`, the reference agent and the measurement code (`harness.py:194-203`).
  - The learning modules do not import `opponents` (`tests/test_harness.py:84`).
  - Frozen copies deep-copy the counts and never learn (`agents.py:41`, `harness.py:96`).
- **Engine:**
  - Legal actions, the big blind counted as the first raise, round closing, and the zero-sum fold/showdown payoffs
    (`engine.py:93-161`).
  - The seat swap gives each agent both hands in both positions (`harness.py:103`).
- **Learning:**
  - Dirichlet formula (`models.py:97-98`).
  - The 'ratio' estimator implements Eq. (10) exactly and reduces to Eq. (4) when there are no raise-limit counts
    (`models.py:99-104`).
  - Hard/soft updates use the bucket of the board visible at each decision.
  - All of a hand's observations are computed before any is added (`learning.py:66-79`).
  - Fading is applied before adding.
- **Hand reading and search:**
  - Bayes updates with the raise-limit-adjusted likelihood; board cards removed street by street.
  - Branch ranges and the leaf value q·pot − Δ.
  - Max at our nodes, average or minimum at opponent nodes; tie-break toward the passive action.
  - Unbiased MC sampling that excludes known and opponent cards (`montecarlo.py:23-43`); exact river equity.
- **Bootstrap** (`stats.py`): resamples runs and deals together, with the same deal indices for both agents in
  differences. It resamples runs of the two arms independently, even when they share learning seeds (C1, L2, S1, E6).
  That makes the CIs slightly conservative, and the effect is negligible: C1 TAG CI width 0.195 (project) vs 0.199
  (run-paired).
- **Train/dev/test separation:** seed families are disjoint (`harness.py:26, 54-56`); tuning used dev opponents and
  deals only; every frozen result predates the only post-freeze code change.
- **Tests and dry runs:** 120 unit tests pass (72 s). The core, e7 and c1 dry runs pass in a fresh clone. The frozen
  hash matches.

## 4. What I could not check

- **The cross-checks against pokerkit** (evaluator on 20,000 comparisons, engine on 3,000 hands): `pokerkit` is not
  installed, and the review rules forbid installing packages. The scripts exist in `tests/external/` but were not run.
- **Bit-for-bit re-runs of any full experiment** (not allowed: they take hours). I relied on the internal identities
  listed above (L2 / S1 / E5 arms equal to the core runs).
- **The decision-agreement ceiling on actual test decisions** (M5): this needs a short new run (reference vs.
  reference with another MC seed). I estimated it from E4's development spots only.
- **Whether the remaining disagreements are near-ties** (§8.1 point 2, E4): this would need the action values, which
  are not saved.
- **The literature claims** (Hoehn et al. prior strengths of 2 vs 20, Southey et al. on the bias from hands without a
  showdown, Vexbot): I did not access the papers.
- **Figures** were inspected visually only for pages 6 and 12–15. The other figures were checked against the numbers
  they plot, but not visually.
