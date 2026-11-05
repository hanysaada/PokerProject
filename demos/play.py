"""Watch or play hands in the terminal.

  python3 -m demos.play watch [--agent adaptive] [--opponent station] [--hands 5] [--seed 1]
      Our agent vs a simulated opponent. Press Enter after each hand. At every agent decision it
      prints the EV of each action and the opponent's range by bucket (what the agent believes).
      The opponent's cards are shown too (you are the spectator), the agent never sees them.

  python3 -m demos.play play [--agent generic] [--seed 1]
      You play against an agent. Type f / c / r (fold, call/check, raise/bet), q to quit.

Agents: minimax, generic, adaptive, reference. Opponents: nit, tag, station, lag.
In `play`, the adaptive agent learns from you hand by hand; the reference agent needs a P_true,
so it is not offered there.
"""

import argparse

import numpy as np

from pokerai import buckets, cards, engine
from pokerai.agents import make_agent
from pokerai.engine import CALL, FOLD, RAISE
from pokerai.hand_range import read_range
from pokerai.match import HandResult, record_for
from pokerai.opponents import SimOpponent, p_true


def action_word(action, pub_before, you=False):
    owed = engine.to_call(pub_before)
    w = {FOLD: "fold", CALL: "check" if owed == 0 else "call", RAISE: "bet" if owed == 0 else "raise"}[action]
    return w if you else w + "s"


def bucket_name(hole, board):
    return buckets.bucket_names()[buckets.bucket(hole, board)]


class Narrator:
    """Wraps an agent so every decision is printed with its EVs and the agent's read of the range."""

    def __init__(self, agent, label):
        self.agent, self.label = agent, label

    def act(self, view):
        a = self.agent.act(view)
        pub = view.pub
        mass = read_range(self.agent.model, view.hole, pub, 1 - view.player).bucket_mass(
            buckets.bucket_all(pub.board))
        evs = "  ".join(f"{engine.ACTION_NAMES[k]} {v:+.2f}" for k, v in sorted(self.agent.last_values.items()))
        read = " ".join(f"{n}={m:.0%}" for n, m in zip(buckets.bucket_names(), mass))
        print(f"      {self.label} thinks: EV [{evs}]   opponent range: {read}")
        return a

    def end_hand(self, record):
        self.agent.end_hand(record)


class Human:
    def act(self, view):
        pub = view.pub
        legal = engine.legal_actions(pub)
        owed = engine.to_call(pub)
        names = {FOLD: "f=fold", CALL: "c=check" if owed == 0 else f"c=call {owed}",
                 RAISE: ("r=bet " if owed == 0 else "r=raise +") + str(engine.RAISE_UNIT)}
        print(f"      you: {cards.cards_str(view.hole, True)} (bucket {bucket_name(view.hole, pub.board)})"
              f"  pot {engine.pot(pub)}  to call {owed}")
        keys = {"f": FOLD, "c": CALL, "r": RAISE}
        while True:
            choice = input("      your move [" + " / ".join(names[a] for a in legal) + "]: ").strip().lower()
            if choice == "q":
                raise KeyboardInterrupt
            if choice in keys and keys[choice] in legal:
                return keys[choice]
            print("      not a legal move")


def run_hand(deal, button, players, labels, show_all_cards):
    """Play one hand and narrate it. Returns the HandResult."""
    pub = engine.start(button)
    be = "are" if labels[button] == "you" else "is"
    post = "post" if labels[1 - button] == "you" else "posts"
    print(f"  {labels[button]} {be} the button (small blind {engine.SB}), {labels[1 - button]} {post} {engine.BB}")
    if show_all_cards:
        for s in (0, 1):
            print(f"  {labels[s]}: {cards.cards_str(deal.holes[s], True)}  (pre-flop bucket "
                  f"{bucket_name(deal.holes[s], ())})")
    while not engine.is_terminal(pub):
        if pub.round_over:
            pub = engine.next_street(pub, deal)
            print(f"  --- {engine.STREET_NAMES[pub.street]}: {cards.cards_str(pub.board, True)}   pot {engine.pot(pub)}")
            if show_all_cards:
                print("      buckets now: " + ", ".join(f"{labels[s]} {bucket_name(deal.holes[s], pub.board)}"
                                                     for s in (0, 1)))
            continue
        seat = pub.to_act
        a = players[seat].act(engine.view(pub, deal, seat))
        print(f"    {labels[seat]} {action_word(a, pub, labels[seat] == 'you')}")
        pub = engine.apply_action(pub, a)
    result = HandResult(engine.payoff(pub, deal), pub, deal, pub.folded < 0)
    if result.showdown:
        print("  showdown: " + ", ".join(f"{labels[s]} {cards.cards_str(deal.holes[s], True)}" for s in (0, 1)))
    print(f"  result: {labels[0]} {result.payoffs[0]:+d}, {labels[1]} {result.payoffs[1]:+d}")
    for s in (0, 1):
        hook = getattr(players[s], "end_hand", None)
        if hook:
            hook(record_for(result, s))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("watch", "play"))
    ap.add_argument("--agent", default=None)
    ap.add_argument("--opponent", default="station")
    ap.add_argument("--hands", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--mc", type=int, default=300)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    total = [0, 0]

    if args.mode == "watch":
        kind = args.agent or "adaptive"
        target = p_true(args.opponent)
        agent = make_agent(kind, seed=args.seed, mc_samples=args.mc, p_true_model=target)
        players = (Narrator(agent, kind), SimOpponent(target, seed=args.seed + 1))
        labels = (kind, args.opponent)
        hands = args.hands
    else:
        kind = args.agent or "generic"
        if kind == "reference":
            raise SystemExit("the reference agent needs a P_true; choose minimax, generic or adaptive")
        players = (Human(), make_agent(kind, seed=args.seed, mc_samples=args.mc))
        labels = ("you", kind)
        hands = 10 ** 9

    try:
        for i in range(hands):
            print(f"\n=== hand {i + 1} ===")
            res = run_hand(engine.make_deal(rng), i % 2, players, labels, args.mode == "watch")
            total = [total[0] + res.payoffs[0], total[1] + res.payoffs[1]]
            print(f"  running total: {labels[0]} {total[0]:+d}, {labels[1]} {total[1]:+d}")
            if args.mode == "watch" and i + 1 < hands:
                input("  [Enter for the next hand]")
    except (KeyboardInterrupt, EOFError):
        print("\nstopped.")
    print(f"\nfinal: {labels[0]} {total[0]:+d}, {labels[1]} {total[1]:+d} over {i + 1} hands")


if __name__ == "__main__":
    main()
