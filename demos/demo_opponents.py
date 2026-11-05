"""V3 9.4 check: each opponent type plays hands against a P_default player; VPIP must put it on
the right side of the tight/loose line and AF on the right side of the passive/aggressive line.
Run: python3 -m demos.demo_opponents [hands]"""

import sys
from multiprocessing import Pool

import numpy as np

from pokerai import engine
from pokerai.match import play_hand
from pokerai.models import load_p_default
from pokerai.opponents import SimOpponent, TEST_TYPES, p_true
from pokerai.playerstats import PlayerStats


def run(args):
    name, n = args
    model = load_p_default() if name == "p_default" else p_true(name)
    me = SimOpponent(model, seed=100)
    other = SimOpponent(load_p_default(), seed=200)
    rng = np.random.default_rng(300)
    st = PlayerStats()
    for i in range(n):
        res = play_hand(engine.make_deal(rng), i % 2, (me, other), notify=False)
        st.add(res, 0)
    return name, st


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    with Pool(5) as pool:
        res = dict(pool.map(run, [(t, n) for t in ("p_default",) + TEST_TYPES]))
    base = res["p_default"]
    print(f"{n} hands each vs a P_default player\n")
    print(f"{'player':10s} {'VPIP':>6s} {'PFR':>6s} {'AF':>6s} {'fold2bet':>9s} {'WTSD':>6s}   box (tight/loose, passive/aggr.)")
    for name, st in res.items():
        box = "" if name == "p_default" else (
            f"{'loose' if st.vpip > base.vpip else 'tight'}-{'aggressive' if st.af > base.af else 'passive'}")
        print(f"{name:10s} {st.vpip:6.2f} {st.pfr:6.2f} {st.af:6.2f} {st.fold_to_bet:9.2f} {st.wtsd:6.2f}   {box}")
    expect = {"nit": "tight-passive", "tag": "tight-aggressive",
              "station": "loose-passive", "lag": "loose-aggressive"}

    def label(st, tight_loose):
        return f"{'loose' if tight_loose(st) else 'tight'}-{'aggressive' if st.af > base.af else 'passive'}"

    by_vpip = {t: label(res[t], lambda st: st.vpip > base.vpip) for t in TEST_TYPES}
    by_fold = {t: label(res[t], lambda st: st.fold_to_bet < base.fold_to_bet) for t in TEST_TYPES}
    print("\nexpected box with tight/loose from VPIP        :", by_vpip == expect, by_vpip)
    print("expected box with tight/loose from fold-to-bet :", by_fold == expect, by_fold)
