"""EVs that each agent assigns to its actions in a few spots, for different opponent models.
Run: python3 -m demos.demo_decisions"""

from pokerai import cards, engine
from pokerai.agents import make_agent
from pokerai.engine import ACTION_NAMES, CALL, RAISE
from pokerai.opponents import p_true


def play_to(deal, actions_by_street, button=0):
    pub = engine.start(button)
    for street, acts in enumerate(actions_by_street):
        if street > 0:
            pub = engine.next_street(pub, deal)
        for a in acts:
            pub = engine.apply_action(pub, a)
    return pub


SPOTS = [
    ("Bluff spot: 7c 2d on the river, opponent checked to us",
     engine.Deal(holes=(tuple(cards.parse_many("7c 2d")), tuple(cards.parse_many("Ah Qh"))),
                 board=tuple(cards.parse_many("Ks Js 5h 9c 3d"))),
     [[CALL, CALL], [CALL, CALL], [CALL, CALL], [CALL]]),
    ("Top pair: As Kd on Kh 8c 3d, opponent bets the flop",
     engine.Deal(holes=(tuple(cards.parse_many("As Kd")), tuple(cards.parse_many("9h 9d"))),
                 board=tuple(cards.parse_many("Kh 8c 3d 2s 5h"))),
     [[CALL, CALL], [RAISE]]),
    ("Medium hand: 8s 8d on Ks Js 5h 9c, opponent bets the turn",
     engine.Deal(holes=(tuple(cards.parse_many("8s 8d")), tuple(cards.parse_many("Qd Td"))),
                 board=tuple(cards.parse_many("Ks Js 5h 9c 3d"))),
     [[CALL, CALL], [CALL, CALL], [RAISE]]),
]

if __name__ == "__main__":
    for title, deal, acts in SPOTS:
        pub = play_to(deal, acts)
        print(title)
        for kind, model_name in (("generic", "-"), ("minimax", "-"), ("reference", "nit"),
                                 ("reference", "station"), ("reference", "lag")):
            agent = make_agent(kind, seed=3, mc_samples=2000, p_true_model=p_true(model_name)
                               if model_name != "-" else None)
            a = agent.act(engine.view(pub, deal, 0))
            ev = "  ".join(f"{ACTION_NAMES[k]:5s}{v:+6.2f}" for k, v in sorted(agent.last_values.items()))
            label = kind if model_name == "-" else f"{kind}({model_name})"
            print(f"  {label:20s} {ev}   -> {ACTION_NAMES[a]}")
        print()
