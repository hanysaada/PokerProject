"""Show equities and buckets of example hands on each street. Run: python3 -m demos.demo_buckets"""

import time

import numpy as np

from pokerai import buckets, cards

HANDS = ["As Ah", "As Kd", "Qd Jd", "8s 8d", "7c 2d", "Th 9h"]
BOARD = cards.parse_many("Kh 9c 2h 5s Jh")

if __name__ == "__main__":
    print("board:", cards.cards_str(BOARD, True))
    print(f"{'hand':8s}" + "".join(f"{s:>16s}" for s in ("preflop", "flop", "turn", "river")))
    for h in HANDS:
        hole = cards.parse_many(h)
        row = f"{cards.cards_str(hole, True):8s}"
        for n in (0, 3, 4, 5):
            eq = buckets.equity_all(BOARD[:n])[cards.combo_index(*hole)]
            b = buckets.bucket(hole, BOARD[:n])
            row += f"{eq:10.3f} ({buckets.BUCKET_NAMES[b]:>2s})"
        print(row)
    print()
    rng = np.random.default_rng(1)
    for n, name in ((3, "flop"), (4, "turn"), (5, "river")):
        boards = [rng.choice(52, size=n, replace=False) for _ in range(20)]
        t0 = time.perf_counter()
        for b in boards:
            buckets.equity_all(b)
        print(f"buckets for all 1326 hands on a new {name} board: {(time.perf_counter() - t0) / 20 * 1000:.0f} ms")
