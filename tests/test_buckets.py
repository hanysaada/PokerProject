import itertools
import unittest

import numpy as np

from pokerai import buckets, cards
from pokerai.evaluator import eval_hands


def brute_river(hole, board):
    used = set(hole) | set(board)
    rest = [c for c in range(52) if c not in used]
    me = eval_hands(np.array(hole + board))
    opp = eval_hands(np.array([[a, b] + board for a, b in itertools.combinations(rest, 2)]))
    return ((opp < me).sum() + 0.5 * (opp == me).sum()) / len(opp)


def eq_of(eq, text):
    return float(eq[cards.combo_index(*cards.parse_many(text))])


class TestEquity(unittest.TestCase):
    def test_river_exact_matches_brute_force(self):
        rng = np.random.default_rng(4)
        for _ in range(5):
            d = [int(c) for c in rng.permutation(52)[:7]]
            hole, board = d[:2], d[2:]
            eq = buckets.river_equity_all(board)
            self.assertAlmostEqual(float(eq[cards.combo_index(*hole)]), brute_river(hole, board), places=9)

    def test_turn_exact_matches_brute_force(self):
        hole, b4 = cards.parse_many("Kd Qd"), cards.parse_many("2d 7d 9h Jc")
        eq = buckets.turn_equity_all(b4)
        used = set(hole) | set(b4)
        vals = []
        for r in (c for c in range(52) if c not in used):
            full = b4 + [r]
            rest = [c for c in range(52) if c not in used and c != r]
            me = eval_hands(np.array(hole + full))
            opp = eval_hands(np.array([[a, b] + full for a, b in itertools.combinations(rest, 2)]))
            vals.append(((opp < me).sum() + 0.5 * (opp == me).sum()) / len(opp))
        self.assertAlmostEqual(float(eq[cards.combo_index(*hole)]), float(np.mean(vals)), places=9)

    def test_blocked_combos_are_nan(self):
        board = cards.parse_many("2c 7d 9h Jc 3s")
        eq = buckets.river_equity_all(board)
        self.assertEqual(int(np.isnan(eq).sum()), 1326 - 47 * 46 // 2)
        self.assertTrue(np.isnan(eq_of(eq, "2c As")))

    def test_preflop_known_values(self):
        pre = buckets.equity_all(())
        for hand, known in (("As Ah", 0.852), ("Ks Kh", 0.824), ("As Ks", 0.670),
                            ("As Kd", 0.654), ("7s 2d", 0.346)):
            self.assertAlmostEqual(eq_of(pre, hand), known, delta=0.01, msg=hand)

    def test_flop_is_deterministic_and_close_to_exact(self):
        b3 = cards.parse_many("2c 7d 9h")
        a = buckets.flop_equity_all(b3)
        b = buckets.flop_equity_all(b3)
        np.testing.assert_array_equal(a, b)
        # sampled flop equity of a strong and a weak hand is near the exact value
        exact_aa = np.mean([eq_of(buckets.turn_equity_all(b3 + [t]), "As Ah")
                            for t in range(52) if t not in b3 + cards.parse_many("As Ah")])
        self.assertAlmostEqual(eq_of(a, "As Ah"), exact_aa, delta=0.03)


class TestBuckets(unittest.TestCase):
    def test_each_bucket_holds_about_20_percent(self):
        rng = np.random.default_rng(99)          # different seed from the calibration build
        for n_cards, n_boards in ((0, 1), (3, 40), (4, 40), (5, 300)):
            counts = np.zeros(buckets.NUM_BUCKETS)
            for _ in range(n_boards):
                b = buckets.bucket_all(rng.choice(52, size=n_cards, replace=False))
                counts += np.bincount(b[b >= 0], minlength=buckets.NUM_BUCKETS)
            share = counts / counts.sum()
            for s in share:
                self.assertGreater(s, 0.15, (n_cards, share))
                self.assertLess(s, 0.25, (n_cards, share))

    def test_buckets_monotone_in_equity(self):
        board = cards.parse_many("2c 7d 9h Jc")
        eq = buckets.equity_all(board)
        b = buckets.bucket_all(board)
        ok = b >= 0
        order = np.argsort(eq[ok])
        self.assertTrue(np.all(np.diff(b[ok][order]) >= 0))

    def test_deterministic_across_cache_clears(self):
        board = cards.parse_many("Ks 8h 3d")
        first = buckets.bucket_all(board).copy()
        buckets._bucket_all_cached.cache_clear()
        np.testing.assert_array_equal(first, buckets.bucket_all(board))
        # card order does not matter
        np.testing.assert_array_equal(first, buckets.bucket_all(board[::-1]))

    def test_same_hand_changes_bucket_across_streets(self):
        hole = cards.parse_many("As Kd")
        full = cards.parse_many("2c 7h 9s 4d Jc")
        self.assertEqual(buckets.bucket(hole, []), 4)          # AK pre-flop: very strong
        self.assertLess(buckets.bucket(hole, full), 3)         # missed board on the river
        self.assertEqual(buckets.bucket(hole, cards.parse_many("Ac Kh 3s")), 4)  # top two pair

    def test_blocked_bucket_is_minus_one(self):
        b = buckets.bucket_all(cards.parse_many("2c 7h 9s"))
        self.assertEqual(int(b[cards.combo_index(*cards.parse_many("2c As"))]), -1)
        with self.assertRaises(ValueError):
            buckets.bucket(cards.parse_many("2c As"), cards.parse_many("2c 7h 9s"))


if __name__ == "__main__":
    unittest.main()
