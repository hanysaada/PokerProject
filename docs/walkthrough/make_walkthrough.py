"""Full worked example: real hands played by our adaptive agent, traced step by step.

    python3 docs/walkthrough/make_walkthrough.py   ->  docs/walkthrough/full_hand_walkthrough.md

Every number comes from the project's own code (same functions the agent uses). At each of the agent's decisions the
look-ahead tree is traced with the same random numbers as the agent's own search, and the script checks that the traced
values equal the values the agent computed.
"""

import os

import numpy as np

from pokerai import buckets, cards, engine, learning
from pokerai.agents import make_agent
from pokerai.engine import CALL, FOLD, RAISE
from pokerai.hand_range import read_range
from pokerai.match import HandResult, record_for
from pokerai.montecarlo import equity
from pokerai.opponents import SimOpponent, p_true

HERE = os.path.dirname(os.path.abspath(__file__))
B = ["Very weak", "Weak", "Medium", "Strong", "Very strong"]
SIT = ["nobody has bet", "facing a bet", "facing a bet (river)", "facing a re-raise", "facing a re-raise (river)"]
OPP_NAME = "tag"
MC = 1000
OUT = []


def w(s=""):
    OUT.append(s)


def cs(cl):
    return " ".join(cards.to_str(int(c), True) for c in cl) if len(cl) else "(none yet)"


def pct(v):
    return f"{100 * v:.0f}%"


def act_word(a, pub):
    owed = engine.to_call(pub)
    return {FOLD: "fold", CALL: "check" if owed == 0 else "call", RAISE: "bet" if owed == 0 else "raise"}[a]


def ev_word_sa(situation, action):
    if situation == 0:
        return {CALL: "check", RAISE: "bet"}[action]
    return {FOLD: "fold", CALL: "call", RAISE: "raise"}[action]


def ev_word(e):
    return ev_word_sa(e.situation, e.action)


def fmt(v):
    return "0" if abs(v) < 5e-3 else f"{v:+.2f}"


def mass_row(rng, bvec):
    m = rng.bucket_mass(bvec, 5)
    return "| " + " | ".join(pct(x) for x in m) + " |"


def table_rows(model, rows):
    t = model.table()
    lines = ["| row | fold | call/check | raise/bet | observations so far |", "|---|---|---|---|---|"]
    for s, k in rows:
        n = model.counts[s, k].sum() + model.cap_counts[s, k].sum()
        lines.append(f"| {SIT[s]}, {B[k]} | {pct(t[s, k, 0])} | {pct(t[s, k, 1])} | {pct(t[s, k, 2])} | {n:.2f} |")
    return lines


# ------------------------------------------------------------------ traced search (mirrors pokerai/expectimax.py)
def trace_values(agent, hole, pub, opp_range):
    """Re-run the agent's look-ahead exactly as pokerai/expectimax.py does, recording every step."""
    search, model = agent.search, agent.model
    me, root = pub.to_act, pub.contrib[pub.to_act]
    bvec = buckets.bucket_all(pub.board, model.num_buckets)
    lines = []

    def after(p, rng, depth, label):
        pad = "    " * depth
        spent = p.contrib[me] - root
        if p.folded == me:
            if spent == 0:
                lines.append(f"{pad}- {label} → we give up now and add nothing more → **0**")
            else:
                lines.append(f"{pad}- {label} → we give up: lose the {spent} we added → **{-spent:+.2f}**")
            return -float(spent)
        if p.folded >= 0:
            v = engine.pot(p) - spent
            lines.append(f"{pad}- {label} → they fold: we win the pot {engine.pot(p)} − {spent} we added → **{v:+.2f}**")
            return float(v)
        if p.round_over:
            q = equity(hole, p.board, rng.w, search.mc_samples, search.rng)
            v = q * engine.pot(p) - spent
            lines.append(f"{pad}- {label} → round ends. Monte Carlo vs this branch's range "
                         f"(VW..VS {', '.join(pct(x) for x in rng.bucket_mass(bvec, 5))}): chance of winning "
                         f"**{q:.2f}** → {q:.2f} × pot {engine.pot(p)} − {spent} = **{v:+.2f}**")
            return v
        if p.to_act == me:
            lines.append(f"{pad}- {label} → **our turn again** (we take the best):")
            vals = {a: after(engine.apply_action(p, a), rng, depth + 1, f"we {act_word(a, p)}")
                    for a in engine.legal_actions(p)}
            best = max(vals.values())
            lines.append(f"{pad}    - best of these = **{best:+.2f}**")
            return best
        sit, cap = engine.situation(p), engine.cap_reached(p)
        probs = rng.response_probs(model, sit, cap, bvec)
        legal = engine.legal_actions(p)
        lines.append(f"{pad}- {label} → **their turn** ({SIT[sit]}). Predicted replies (Step 2): "
                     + ", ".join(f"{act_word(r, p)} {pct(probs[r])}" for r in legal))
        vals = {}
        for r in legal:
            vals[r] = after(engine.apply_action(p, r), rng.branch(model, sit, cap, r, bvec), depth + 1,
                            f"they {act_word(r, p)} ({pct(probs[r])})")
        avg = float(sum(probs[r] * vals[r] for r in legal))
        lines.append(f"{pad}    - average = " + " + ".join(f"{probs[r]:.2f}×({vals[r]:+.2f})" for r in legal)
                     + f" = **{avg:+.2f}**")
        return avg

    vals = {}
    for a in engine.legal_actions(pub):
        vals[a] = after(engine.apply_action(pub, a), opp_range, 0, f"**{act_word(a, pub).upper()}**")
    return vals, lines


# ------------------------------------------------------------------ one hand
def play_traced_hand(no, deal, button, agent, opp, opp_model):
    w(f"## Hand {no}")
    w()
    w(f"Our agent holds **{cs(deal.holes[0])}**. "
      f"(Spectator view only — the agent never sees this: the opponent holds **{cs(deal.holes[1])}**.)")
    who = "our agent" if button == 0 else "the opponent"
    w(f"Button / small blind: {who}. Blinds 1 and 2; every bet or raise is 2 chips.")
    w()
    pub = engine.start(button)
    shown = 0
    while not engine.is_terminal(pub):
        if pub.round_over:
            pub = engine.next_street(pub, deal)
            w(f"### {engine.STREET_NAMES[pub.street].capitalize()}: board {cs(pub.board)} — pot {engine.pot(pub)}")
            w()
            continue
        if shown == 0 and pub.street == 0:
            w(f"### Pre-flop — pot {engine.pot(pub)}")
            w()
            shown = 1
        seat = pub.to_act
        view = engine.view(pub, deal, seat)
        if seat == 1:
            k = buckets.bucket(view.hole, pub.board)
            sit, cap = engine.situation(pub), engine.cap_reached(pub)
            p = opp_model.probs(sit, k, cap)
            a = opp.act(view)
            w(f"**Opponent's turn** ({SIT[sit]}). Spectator view: its hand is *{B[k]}*; its hidden strategy says "
              + ", ".join(f"{act_word(r, pub)} {pct(p[r])}" for r in engine.legal_actions(pub))
              + f". It randomly picks: **{act_word(a, pub)}**."
              + (" (An unlikely choice — the opponent's strategy is random, which is why the agent has to learn "
                 "probabilities, not rules.)" if p[a] < 0.1 else ""))
            w()
        else:
            hole = view.hole
            k = buckets.bucket(hole, pub.board)
            eq_rand = float(buckets.equity_all(pub.board)[cards.combo_index(*hole)])
            w(f"**Our agent's turn** ({SIT[engine.situation(pub)]}, {engine.to_call(pub)} to call).")
            w()
            w(f"*Step 0 — buckets.* Our hand's equity against a random hand is {eq_rand:.2f} → bucket **{B[k]}**.")
            w()
            rng = read_range(agent.model, hole, pub, 1)
            bvec = buckets.bucket_all(pub.board)
            opp_actions = [e for e in pub.history if e.player == 1]
            w("*Step 1 — reading their hand* (built from their actions so far: "
              + (", ".join(f"{engine.STREET_NAMES[e.street]} {ev_word(e)}" for e in opp_actions) or "none")
              + "). Their range, grouped by bucket:")
            w()
            w("| Very weak | Weak | Medium | Strong | Very strong |")
            w("|---|---|---|---|---|")
            w(mass_row(rng, bvec))
            w()
            seed = 1000 * no + len(pub.history)
            agent.search.rng = np.random.default_rng(seed)
            vals, lines = trace_values(agent, hole, pub, rng)
            agent.search.rng = np.random.default_rng(seed)
            real = agent.search.action_values(hole, pub, rng)
            assert all(abs(real[x] - vals[x]) < 1e-9 for x in real), (real, vals)
            w("*Steps 2, 3 and 3b — predicting replies, looking ahead to the end of this betting round, Monte Carlo "
              "at the endings:*")
            w()
            OUT.extend(lines)
            w()
            best = max((FOLD, CALL, RAISE), key=lambda x: (vals.get(x, -1e9), -x))
            w("*Step 4 — choose:* " + ", ".join(f"{act_word(x, pub)} **{fmt(vals[x])}**" for x in sorted(vals))
              + f" → the agent plays **{act_word(best, pub).upper()}**. "
              "(Checked: these are exactly the values the agent itself computed.)")
            w()
            a = best
        pub = engine.apply_action(pub, a)
    result = HandResult(engine.payoff(pub, deal), pub, deal, pub.folded < 0)
    if result.showdown:
        w(f"### Showdown: our {cs(deal.holes[0])} vs their {cs(deal.holes[1])} on {cs(deal.board)} → "
          f"we {'win' if result.payoffs[0] > 0 else 'lose' if result.payoffs[0] < 0 else 'split'} "
          f"**{result.payoffs[0]:+d}** chips.")
    else:
        who = "We" if pub.folded == 0 else "They"
        w(f"### {who} folded → we {'win' if result.payoffs[0] > 0 else 'lose'} **{result.payoffs[0]:+d}** chips. "
          "The opponent's cards are **never shown** to the agent.")
    w()
    return result


def learn_traced(no, agent, result):
    rec = record_for(result, 0)
    obs = learning.observations(agent.model, rec, with_cap=True)
    kind = "HARD update (their cards were shown)" if rec.opp_hole is not None else \
        "SOFT update (their cards were never shown)"
    w(f"### Step 5 — learning after hand {no}: {kind}")
    w()
    w(f"The opponent made {len(obs)} decision(s) in this hand; each is one observation:")
    w()
    w("| # | situation | their action | added to buckets (VW / W / M / S / VS) |")
    w("|---|---|---|---|")
    touched = []
    for i, (s, wts, a, cap) in enumerate(obs, 1):
        w(f"| {i} | {SIT[s]}{' (raise limit reached)' if cap else ''} | {ev_word_sa(s, a)} | "
          + " / ".join(f"+{x:.2f}" for x in wts) + " |")
        for k in range(5):
            if wts[k] > 0.005 and (s, k) not in touched:
                touched.append((s, k))
    w()
    if rec.opp_hole is None:
        w("Because the cards stayed hidden, each observation is split over the buckets by how likely each bucket was, "
          "given everything the opponent did in the hand (Step 1's reading at the end of the hand).")
    else:
        w("Because the cards were shown, the agent knows the opponent's real bucket at each decision and adds a "
          "whole +1 there.")
    w()
    touched = sorted(touched)[:8]
    before = table_rows(agent.model, touched)
    learning.update(agent.model, rec)
    after = table_rows(agent.model, touched)
    w("The table rows that changed most, **before** this hand:")
    w()
    OUT.extend(before)
    w()
    w("…and **after** the update (formula: (20 × starting guess + counts) ÷ (20 + observations)):")
    w()
    OUT.extend(after)
    w()


def find_deals():
    """Two deals from fixed seeds: one where the opponent folds (soft) and one that reaches showdown (hard)."""
    rng = np.random.default_rng(7)
    found = {}
    for i in range(400):
        deal = engine.make_deal(rng)
        a = make_agent("adaptive", seed=1, mc_samples=200, alpha=20)
        o = SimOpponent(p_true(OPP_NAME), seed=100 + i)
        from pokerai.match import play_hand
        r = play_hand(deal, i % 2, (a, o), notify=False)
        flops = any(e.street >= 1 for e in r.pub.history)
        key = "hard" if r.showdown else ("soft" if r.pub.folded == 1 and flops else None)
        if key and key not in found and len(r.pub.history) >= 5:
            found[key] = (i, deal)
        if len(found) == 2:
            return found
    return found


def main():
    buckets.set_num_buckets(5)
    deals = find_deals()
    model = p_true(OPP_NAME)
    agent = make_agent("adaptive", seed=1, mc_samples=MC, alpha=20)
    w("# A full worked example: two real hands, step by step")
    w()
    w("*Generated by `docs/walkthrough/make_walkthrough.py` from the project's own code — every number below was "
      "computed by the agent, not written by hand.*")
    w()
    w("**Setup.** Our adaptive agent plays a simulated **TAG** (tight-aggressive) opponent. The agent has never seen "
      "this opponent, so its table starts as the generic guess P_default, with alpha = 20 "
      "(\"pretend we already saw 20 typical hands per row\"). Monte Carlo uses 1,000 simulations. "
      "Hand 1 ends with a fold (so the agent learns with a **soft** update); hand 2 reaches a showdown "
      "(a **hard** update) — with the table already changed by hand 1.")
    w()
    w("**Reminder of the steps.** Step 0 buckets · Step 1 read their hand (Bayes) · Step 2 predict their reply · "
      "Step 3 look ahead (Expectimax) · Step 3b Monte Carlo at the endings · Step 4 choose · Step 5 learn.")
    w()
    w("**How to read a look-ahead tree.** Each top-level line is one action the agent could take now. Indented "
      "lines are what could happen next, up to the end of the current betting round. At *their turn* the "
      "values are **averaged** using the predicted chances (Step 2); at *our turn again* the agent takes the "
      "**best** one. An ending where the round closes is scored with Monte Carlo (Step 3b): chance of winning × pot − "
      "chips we added since now. The range shown at each ending is the opponent's range *in that branch* — a "
      "player who calls or raises is re-read as stronger. All values are chips won or lost compared with now.")
    w()
    w("**The 5 situations of the table:** " + "; ".join(f"{i}. {s}" for i, s in enumerate(SIT, 1)) + ".")
    w()
    w("---")
    w()
    for no, key in ((1, "soft"), (2, "hard")):
        i, deal = deals[key]
        opp = SimOpponent(model, seed=100 + i)
        res = play_traced_hand(no, deal, i % 2, agent, opp, model)
        learn_traced(no, agent, res)
        w("---")
        w()
    w("## What to notice")
    w()
    w("- **Step 1** turns every opponent action into a new guess about their cards; the guess depends on the table.")
    w("- **Steps 2–3b** happen inside one look-ahead: each reply branch gets its own range and its own Monte Carlo "
      "number, and the averages and maxima combine them into one value per action.")
    w("- **Step 5** changes only the table. A soft update spreads one observation over likely buckets; a hard update "
      "puts a whole +1 in the real bucket. Each row moves only a little per hand (alpha = 20), which is why learning "
      "takes ~200 hands to settle.")
    with open(os.path.join(HERE, "full_hand_walkthrough.md"), "w") as f:
        f.write("\n".join(OUT) + "\n")
    print("written", os.path.join(HERE, "full_hand_walkthrough.md"), len(OUT), "lines")


if __name__ == "__main__":
    main()
