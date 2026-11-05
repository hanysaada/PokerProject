import unittest

import numpy as np

from pokerai import cards, engine
from pokerai.buckets import bucket_all
from pokerai.cards import combo_index
from pokerai.engine import CALL, RAISE
from pokerai.hand_range import Range, read_range
from pokerai.models import load_p_default
from pokerai.montecarlo import equity, exact_river_equity
from pokerai.opponents import p_true


def single(text):
    w = np.zeros(1326)
    w[combo_index(*cards.parse_many(text))] = 1.0
    return w


class TestMonteCarlo(unittest.TestCase):
    def test_known_preflop_matchups(self):
        rng = np.random.default_rng(0)
        for hero, villain, known in (("As Ks", "Qh Qd", 0.46), ("Ah Ad", "Kc Kd", 0.82),
                                     ("7h 2c", "As Kd", 0.33)):
            e = equity(cards.parse_many(hero), [], single(villain), 40000, rng)
            self.assertAlmostEqual(e, known, delta=0.015, msg=f"{hero} vs {villain}")

    def test_river_exact_vs_brute(self):
        board = cards.parse_many("2c 7d 9h Jc 3s")
        hero = cards.parse_many("As Ah")
        r = Range.uniform(hero + board)
        e = exact_river_equity(hero, board, r.w)
        from pokerai.buckets import river_equity_all
        self.assertAlmostEqual(e, float(river_equity_all(board)[combo_index(*hero)]), places=9)

    def test_turn_mc_converges_to_exact(self):
        hero, board = cards.parse_many("Kd Qd"), cards.parse_many("2d 7d 9h Jc")
        r = Range.uniform(hero + board)
        exact = np.mean([exact_river_equity(hero, board + [c], r.remove_cards([c]).w)
                         for c in range(52) if c not in hero + board])
        rng = np.random.default_rng(1)
        e = equity(hero, board, r.w, 30000, rng)
        self.assertAlmostEqual(e, exact, delta=0.012)

    def test_mc_never_deals_known_cards(self):
        hero, board = cards.parse_many("As Ah"), cards.parse_many("Ks Kh Kd")
        w = single("Kc 2d")        # villain has quads; hero can only win with... nothing: equity ~0
        e = equity(hero, board, w, 5000, np.random.default_rng(2))
        self.assertLess(e, 0.01)


class TestRange(unittest.TestCase):
    def test_uniform_blocks_known_cards(self):
        r = Range.uniform(cards.parse_many("As Ah 2c"))
        self.assertAlmostEqual(r.w.sum(), 1.0)
        self.assertEqual(int((r.w > 0).sum()), 49 * 48 // 2)
        self.assertEqual(r.w[combo_index(*cards.parse_many("As Kd"))], 0.0)

    def test_raise_makes_range_stronger(self):
        pd = load_p_default()
        board = cards.parse_many("Kh 9c 2h")
        b = bucket_all(board)
        r = Range.uniform(cards.parse_many("As Ad") + board)
        before = r.bucket_mass(b)
        after = r.observe(pd, 0, False, RAISE, b).bucket_mass(b)
        self.assertGreater(after[4], before[4])
        self.assertLess(after[0] + after[1], before[0] + before[1])

    def test_call_range_differs_from_raise_range(self):
        board = cards.parse_many("Kh 9c 2h")
        b = bucket_all(board)
        r = Range.uniform(cards.parse_many("As Ad") + board)
        for model in (load_p_default(), p_true("tag")):
            call = r.branch(model, 1, False, CALL, b).bucket_mass(b)
            raise_ = r.branch(model, 1, False, RAISE, b).bucket_mass(b)
            self.assertGreater(raise_[4], call[4] + 0.05, model.name)

    def test_response_probs(self):
        board = cards.parse_many("Kh 9c 2h")
        b = bucket_all(board)
        r = Range.uniform(cards.parse_many("As Ad") + board)
        pd = load_p_default()
        p = r.response_probs(pd, 1, False, b)
        self.assertAlmostEqual(p.sum(), 1.0)
        # P(response) = sum over buckets of (range mass in the bucket) * row of that bucket
        np.testing.assert_allclose(p, r.bucket_mass(b) @ pd.table()[1], atol=1e-12)
        self.assertEqual(r.response_probs(pd, 1, True, b)[2], 0.0)

    def test_read_range_replays_history(self):
        pd = load_p_default()
        deal = engine.Deal(holes=(tuple(cards.parse_many("As Ad")), tuple(cards.parse_many("Kc Qc"))),
                           board=tuple(cards.parse_many("Kh 9c 2h 5s Jh")))
        pub = engine.start(0)
        pub = engine.apply_action(pub, RAISE)       # seat 0 raises
        pub = engine.apply_action(pub, CALL)        # seat 1 calls (situation 3, earlier raise)
        pub = engine.next_street(pub, deal)
        pub = engine.apply_action(pub, RAISE)       # seat 1 bets the flop
        got = read_range(pd, deal.holes[0], pub, opp=1)
        r = Range.uniform(list(deal.holes[0]))
        r = r.observe(pd, 3, False, CALL, bucket_all(()))
        r = r.remove_cards(deal.board[:3])
        r = r.observe(pd, 0, False, RAISE, bucket_all(deal.board[:3]))
        np.testing.assert_allclose(got.w, r.w)
        self.assertEqual(got.w[combo_index(*cards.parse_many("Kh Qd"))], 0.0)   # blocked by board


if __name__ == "__main__":
    unittest.main()
