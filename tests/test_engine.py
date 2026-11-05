import unittest

import numpy as np

from pokerai import cards, engine
from pokerai.engine import CALL, FOLD, RAISE
from pokerai.match import play_hand


def deal_from(h0, h1, board):
    return engine.Deal(holes=(tuple(cards.parse_many(h0)), tuple(cards.parse_many(h1))),
                       board=tuple(cards.parse_many(board)))


def run(pub, deal, actions):
    """Apply a list of actions, advancing streets automatically."""
    for a in actions:
        while pub.round_over and not engine.is_terminal(pub):
            pub = engine.next_street(pub, deal)
        pub = engine.apply_action(pub, a)
    return pub


class Scripted:
    def __init__(self, actions):
        self.actions = list(actions)

    def act(self, view):
        return self.actions.pop(0)


class RandomAgent:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.records = []

    def act(self, view):
        legal = engine.legal_actions(view.pub)
        return int(self.rng.choice(legal))

    def end_hand(self, record):
        self.records.append(record)


DEAL = deal_from("As Ah", "Ks Kh", "2c 7d 9h Jc 3s")


class TestStartAndOrder(unittest.TestCase):
    def test_blinds_and_first_to_act(self):
        for button in (0, 1):
            pub = engine.start(button)
            self.assertEqual(pub.contrib[button], engine.SB)
            self.assertEqual(pub.contrib[1 - button], engine.BB)
            self.assertEqual(pub.to_act, button)              # small blind acts first pre-flop
            self.assertEqual(engine.to_call(pub), 1)
            self.assertEqual(engine.legal_actions(pub), (FOLD, CALL, RAISE))
            self.assertEqual(engine.situation(pub), 1)         # facing a bet (the big blind)

    def test_postflop_non_button_first(self):
        pub = run(engine.start(0), DEAL, [CALL, CALL])         # limp, big blind checks
        self.assertTrue(pub.round_over)
        pub = engine.next_street(pub, DEAL)
        self.assertEqual(pub.street, 1)
        self.assertEqual(pub.to_act, 1)
        self.assertEqual(len(pub.board), 3)
        self.assertEqual(engine.legal_actions(pub), (CALL, RAISE))
        self.assertEqual(engine.situation(pub), 0)

    def test_big_blind_option_after_limp(self):
        pub = run(engine.start(0), DEAL, [CALL])
        self.assertFalse(pub.round_over)
        self.assertEqual(pub.to_act, 1)
        self.assertEqual(engine.legal_actions(pub), (CALL, RAISE))

    def test_check_check_closes_round(self):
        pub = run(engine.start(0), DEAL, [CALL, CALL])
        pub = engine.next_street(pub, DEAL)
        pub = run(pub, DEAL, [CALL])
        self.assertFalse(pub.round_over)
        pub = run(pub, DEAL, [CALL])
        self.assertTrue(pub.round_over)

    def test_bet_call_closes_round(self):
        pub = run(engine.start(0), DEAL, [CALL, CALL])
        pub = engine.next_street(pub, DEAL)
        pub = run(pub, DEAL, [RAISE, CALL])
        self.assertTrue(pub.round_over)
        self.assertEqual(pub.contrib, (4, 4))


class TestRaisesAndSituations(unittest.TestCase):
    def test_raise_cap_preflop(self):
        # blind counts as raise 1; SB raises (2), BB re-raises (3), SB re-raises (4) -> cap
        pub = run(engine.start(0), DEAL, [RAISE, RAISE, RAISE])
        self.assertEqual(pub.raises, 4)
        self.assertTrue(engine.cap_reached(pub))
        self.assertEqual(engine.legal_actions(pub), (FOLD, CALL))
        self.assertEqual(pub.contrib, (8, 6))

    def test_raise_cap_postflop(self):
        pub = run(engine.start(0), DEAL, [CALL, CALL])
        pub = engine.next_street(pub, DEAL)
        pub = run(pub, DEAL, [RAISE, RAISE, RAISE, RAISE])
        self.assertEqual(engine.legal_actions(pub), (FOLD, CALL))

    def test_situations(self):
        pub = run(engine.start(0), DEAL, [CALL, CALL])
        flop = engine.next_street(pub, DEAL)
        self.assertEqual(engine.situation(flop), 0)                              # nobody has bet
        self.assertEqual(engine.situation(run(flop, DEAL, [RAISE])), 1)          # facing a bet
        self.assertEqual(engine.situation(run(flop, DEAL, [RAISE, RAISE])), 3)   # facing a re-raise
        pre = engine.start(0)
        self.assertEqual(engine.situation(run(pre, DEAL, [RAISE])), 3)           # BB faces SB raise
        # river versions
        pub = run(engine.start(0), DEAL, [CALL, CALL, CALL, CALL, CALL, CALL])
        river = engine.next_street(pub, DEAL)
        self.assertEqual(river.street, 3)
        self.assertEqual(engine.situation(river), 0)
        self.assertEqual(engine.situation(run(river, DEAL, [RAISE])), 2)
        self.assertEqual(engine.situation(run(river, DEAL, [RAISE, RAISE])), 4)

    def test_events_record_situation_and_cap(self):
        pub = run(engine.start(0), DEAL, [RAISE, RAISE, RAISE, CALL])
        sits = [(e.player, e.action, e.situation, e.cap) for e in pub.history]
        self.assertEqual(sits, [(0, RAISE, 1, False), (1, RAISE, 3, False),
                                (0, RAISE, 3, False), (1, CALL, 3, True)])

    def test_illegal_action_rejected(self):
        pub = run(engine.start(0), DEAL, [CALL, CALL])
        pub = engine.next_street(pub, DEAL)
        with self.assertRaises(ValueError):
            engine.apply_action(pub, FOLD)                   # fold when nothing is owed


class TestPayoffs(unittest.TestCase):
    def test_small_blind_folds(self):
        pub = run(engine.start(0), DEAL, [FOLD])
        self.assertTrue(engine.is_terminal(pub))
        self.assertEqual(engine.payoff(pub, DEAL), (-1, 1))

    def test_fold_to_raise(self):
        pub = run(engine.start(1), DEAL, [RAISE, FOLD])      # seat 1 raises to 4, seat 0 folds 2
        self.assertEqual(engine.payoff(pub, DEAL), (-2, 2))

    def test_showdown_winner(self):
        pub = run(engine.start(0), DEAL, [CALL, CALL] + [CALL, CALL] * 3)
        self.assertTrue(engine.is_terminal(pub))
        self.assertEqual(engine.payoff(pub, DEAL), (2, -2))   # aces beat kings

    def test_split_pot(self):
        d = deal_from("2h 3h", "2d 3d", "As Ks Qs Js Ts")
        pub = run(engine.start(0), d, [CALL, CALL] + [CALL, CALL] * 3)
        self.assertEqual(engine.payoff(pub, d), (0, 0))

    def test_view_hides_opponent_cards(self):
        pub = engine.start(0)
        v = engine.view(pub, DEAL, 1)
        self.assertEqual(v.hole, DEAL.holes[1])
        self.assertFalse(hasattr(v, "deal"))
        self.assertNotIn(DEAL.holes[0][0], v.pub.board)


class TestSelfPlay(unittest.TestCase):
    def test_random_hands_conserve_chips(self):
        rng = np.random.default_rng(5)
        a, b = RandomAgent(1), RandomAgent(2)
        n_showdown = 0
        for i in range(20000):
            deal = engine.make_deal(rng)
            res = play_hand(deal, i % 2, (a, b))
            self.assertEqual(sum(res.payoffs), 0)
            self.assertLessEqual(abs(res.payoffs[0]), 4 * engine.MAX_RAISES * engine.RAISE_UNIT)
            n_showdown += res.showdown
            # records: opponent cards only at showdown, and only the opponent's events
            rec = a.records[-1]
            self.assertEqual(rec.opp_hole is not None, res.showdown)
            self.assertTrue(all(e.player == 1 for e in rec.opp_events))
            if res.showdown:
                self.assertEqual(len(res.pub.board), 5)
        self.assertGreater(n_showdown, 0)

    def test_scripted_hand(self):
        res = play_hand(DEAL, 0, (Scripted([RAISE, CALL, CALL, CALL, CALL]),
                                  Scripted([CALL, CALL, CALL, CALL])))
        self.assertTrue(res.showdown)
        self.assertEqual(res.payoffs, (4, -4))


if __name__ == "__main__":
    unittest.main()
