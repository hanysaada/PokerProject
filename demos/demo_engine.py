"""Print a few hand transcripts played by random agents. Run: python3 -m demos.demo_engine"""

import numpy as np

from pokerai import cards, engine
from pokerai.match import play_hand


class RandomAgent:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def act(self, view):
        return int(self.rng.choice(engine.legal_actions(view.pub)))


def describe(e, pub_before):
    owed = engine.to_call(pub_before)
    name = {0: "fold", 1: "check" if owed == 0 else "call", 2: "bet" if owed == 0 else "raise"}[e.action]
    return name


def transcript(deal, button, agents):
    pub = engine.start(button)
    print(f"Seat 0: {cards.cards_str(deal.holes[0], True)}   Seat 1: {cards.cards_str(deal.holes[1], True)}"
          f"   (button = seat {button}, blinds {engine.SB}/{engine.BB})")
    while not engine.is_terminal(pub):
        if pub.round_over:
            pub = engine.next_street(pub, deal)
            print(f"  -- {engine.STREET_NAMES[pub.street]}: {cards.cards_str(pub.board, True)}")
            continue
        seat = pub.to_act
        a = agents[seat].act(engine.view(pub, deal, seat))
        before = pub
        pub = engine.apply_action(pub, a)
        e = pub.history[-1]
        print(f"  seat {seat} {describe(e, before):5s}  situation={e.situation} cap={e.cap}"
              f"  pot={engine.pot(pub)}")
    print("  result:", engine.payoff(pub, deal), "showdown" if pub.folded < 0 else f"seat {pub.folded} folded")
    print()


if __name__ == "__main__":
    rng = np.random.default_rng(2)
    agents = (RandomAgent(10), RandomAgent(11))
    for i in range(3):
        transcript(engine.make_deal(rng), i % 2, agents)
