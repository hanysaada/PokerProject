"""Optional cross-check of the game engine against pokerkit's fixed-limit Hold'em (oracle only).

Random legal action sequences are played in our engine and replayed in pokerkit with the same
cards. At every decision the legal actions must agree (fold allowed? raise allowed?), and the
final chip results must be equal. Run:
    PYTHONPATH=. /tmp/oracle_venv/bin/python tests/external/cross_check_engine_pokerkit.py
"""

import warnings

import numpy as np
from pokerkit import Automation, FixedLimitTexasHoldem

from pokerai import cards, engine
from pokerai.engine import CALL, FOLD, RAISE

AUTO = (Automation.ANTE_POSTING, Automation.BET_COLLECTION, Automation.BLIND_OR_STRADDLE_POSTING,
        Automation.CARD_BURNING, Automation.HOLE_CARDS_SHOWING_OR_MUCKING,
        Automation.HAND_KILLING, Automation.CHIPS_PUSHING, Automation.CHIPS_PULLING)


def pk_state(deal):
    # pokerkit heads-up: player 0 = big blind, player 1 = small blind/button.
    st = FixedLimitTexasHoldem.create_state(AUTO, True, 0, (1, 2), engine.RAISE_UNIT,
                                            engine.RAISE_UNIT, 1000, 2)
    sb_hole, bb_hole = deal.holes[0], deal.holes[1]        # our button = seat 0
    st.deal_hole("".join(cards.to_str(c) for c in bb_hole))
    st.deal_hole("".join(cards.to_str(c) for c in sb_hole))
    return st


def main(n=3000, seed=3):
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(seed)
    mismatches = 0
    for _ in range(n):
        deal = engine.make_deal(rng)
        pub = engine.start(0)
        st = pk_state(deal)
        board_dealt = 0
        while not engine.is_terminal(pub):
            if pub.round_over:
                pub = engine.next_street(pub, deal)
                continue
            while st.can_deal_board():
                k = (3, 1, 1)[board_dealt]
                st.deal_board("".join(cards.to_str(c) for c in deal.board[sum((3, 1, 1)[:board_dealt]):][:k]))
                board_dealt += 1
            pk_actor = 1 if pub.to_act == 0 else 0
            assert st.actor_index == pk_actor, (st.actor_index, pk_actor)
            legal = engine.legal_actions(pub)
            pk_fold = st.can_fold()
            pk_raise = st.can_complete_bet_or_raise_to()
            # Known convention difference: our cap counts the big blind as the first pre-flop
            # bet (casino rule, bet + 3 raises); pokerkit does not. Treat that one spot as agreement.
            if pub.street == 0 and pub.raises == engine.MAX_RAISES:
                pk_raise = False
            if (FOLD in legal) != pk_fold or (RAISE in legal) != pk_raise:
                mismatches += 1
                if mismatches <= 3:
                    print("legal mismatch:", legal, "pokerkit fold/raise:", pk_fold, pk_raise,
                          "street", pub.street, "raises", pub.raises)
                break
            a = int(rng.choice(legal))
            pub = engine.apply_action(pub, a)
            if a == FOLD:
                st.fold()
            elif a == CALL:
                st.check_or_call()
            else:
                st.complete_bet_or_raise_to()
        while st.status and st.can_deal_board():
            k = (3, 1, 1)[board_dealt]
            st.deal_board("".join(cards.to_str(c) for c in deal.board[sum((3, 1, 1)[:board_dealt]):][:k]))
            board_dealt += 1
        if not engine.is_terminal(pub):
            continue
        ours = engine.payoff(pub, deal)
        theirs = (st.payoffs[1], st.payoffs[0])           # back to (our seat 0, our seat 1)
        if tuple(ours) != tuple(theirs):
            mismatches += 1
            if mismatches <= 3:
                print("payoff mismatch:", ours, theirs)
    print(f"hands compared: {n}, mismatches with pokerkit: {mismatches}")


if __name__ == "__main__":
    main()
