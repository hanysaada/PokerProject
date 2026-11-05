"""Hand reading demo: how the opponent's range changes with its actions, and the equity we get.
Run: python3 -m demos.demo_range"""

import numpy as np

from pokerai import cards
from pokerai.buckets import BUCKET_NAMES, bucket_all
from pokerai.engine import CALL, RAISE
from pokerai.hand_range import Range
from pokerai.models import load_p_default
from pokerai.montecarlo import equity
from pokerai.opponents import p_true


def show(label, r, b, hero, board, rng):
    m = r.bucket_mass(b)
    e = equity(hero, board, r.w, 3000, rng)
    print(f"  {label:34s} " + " ".join(f"{n}={x:4.0%}" for n, x in zip(BUCKET_NAMES, m)) + f"   our equity {e:.2f}")


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    hero = cards.parse_many("As Kd")
    board = cards.parse_many("Kh 8c 3d")
    b = bucket_all(board)
    print("We hold", cards.cards_str(hero, True), "on", cards.cards_str(board, True))
    for model in (load_p_default(), p_true("nit"), p_true("station")):
        print(f"\nopponent model: {model.name}")
        r = Range.uniform(hero + board)
        show("start (uniform)", r, b, hero, board, rng)
        bet = r.observe(model, 0, False, RAISE, b)
        show("after the opponent bets", bet, b, hero, board, rng)
        show("  ... and calls our raise", bet.branch(model, 3, False, CALL, b), b, hero, board, rng)
        show("  ... and re-raises our raise", bet.branch(model, 3, False, RAISE, b), b, hero, board, rng)
