# Literature check for alpha (prior strength) and Monte Carlo samples (2026-11-05)

Sources read directly (PDF text extracted locally). Quotes are verbatim.

## Prior strength (our alpha = number of imaginary P_default observations per row)

**[5] Hoehn, Southey, Holte, Bulitko. Effective Short-Term Opponent Exploitation in Simplified Poker. AAAI 2005** (in our proposal)
- MAP estimation with a Beta prior. Default prior Beta(1,1): "pretending we have seen 2 decisions involving each".
- Prior study: "The weak priors assume 2 fictitious points have been observed and the strong priors assume 20 points."
- Result: "the weak priors clearly do better than the strong, allowing for fast adaptation to the correct opponent model. The strong priors perform much more poorly, especially the strong bad prior."
- Also: "It takes 200 hands for parameter learning to almost converge to the maximum ... Results for other opponents are generally worse, requiring several hundred hands for near-convergence."

**[2] Southey et al. Bayes' Bluff: Opponent Modelling in Poker. UAI 2005** (in our proposal)
- Leduc hold'em: "We are using Dirichlet(2, 2, 2) distributions, whose mode is the multinomial (1/3, 1/3, 1/3)", one per information set; matches of 200 hands.
- In our formula this is a weak prior: 6 pseudo-counts (posterior mean) or 3 (MAP).
- Texas hold'em: an expert-defined informed prior instead (not comparable).

=> Both papers from the proposal use **weak priors (about 2-6 imaginary observations)**, and [5] shows a strong prior (20) does worse,
especially when the prior is far from the real opponent - which is our situation (P_default is generic, not fitted).

## Monte Carlo samples

**Billings, Papp, Pena, Schaeffer, Szafron. Using Selective-Sampling Simulations in Poker. AAAI Spring Symposium SS-99-07, 1999**
(same group as [1]; not in our reference list)
- "we performed 500 trials per simulation, since the EVs obtained after 500 trials are quite stable."
- "The difference between [results] after 500 trials and after 2000 trials is small and rarely results in a significant change in an assessment."
- "The difference between 100 trials and 500 trials was much more significant; the variance with 100 trials is far too high."
- Their trial simulates a whole hand per action; ours is a per-leaf equity estimate, so the numbers are indicative, not identical.

=> Supports **500**. Our own check: 500 samples agree with 3000-sample decisions 93.7% of the time (300 -> 87.0%).

## Not checked
- [1] Billings et al. 2002 (AIJ): PDF downloaded, but its text is in an embedded font encoding that could not be extracted.
- [3] Billings et al. IJCAI 2003 and [4] Billings et al. CG 2004: no accessible PDF found at the tried URLs.
- General web search was blocked (search engine bot check), so only these primary sources were used.
