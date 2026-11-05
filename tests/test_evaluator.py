import itertools
import unittest

import numpy as np

from pokerai import cards
from pokerai.evaluator import category, eval_hands, showdown


def ref_rank5(hand):
    """Slow, independent 5-card ranking (sorted-count style). Returns a comparable tuple."""
    ranks = sorted((c >> 2 for c in hand), reverse=True)
    flush = len({c & 3 for c in hand}) == 1
    uniq = sorted(set(ranks), reverse=True)
    straight_high = None
    if len(uniq) == 5:
        if uniq[0] - uniq[4] == 4:
            straight_high = uniq[0]
        elif uniq == [12, 3, 2, 1, 0]:
            straight_high = 3
    groups = sorted(((ranks.count(r), r) for r in uniq), reverse=True)
    shape = [g[0] for g in groups]
    order = [g[1] for g in groups]
    if straight_high is not None and flush:
        return (8, straight_high)
    if shape == [4, 1]:
        return (7, *order)
    if shape == [3, 2]:
        return (6, *order)
    if flush:
        return (5, *ranks)
    if straight_high is not None:
        return (4, straight_high)
    if shape == [3, 1, 1]:
        return (3, *order)
    if shape == [2, 2, 1]:
        return (2, *order)
    if shape == [2, 1, 1, 1]:
        return (1, *order)
    return (0, *ranks)


def ref_best7(hand):
    return max(ref_rank5(h) for h in itertools.combinations(hand, 5))


def score(text):
    return int(eval_hands(np.array(cards.parse_many(text))))


class TestKnownHands(unittest.TestCase):
    def test_category_ladder(self):
        ladder = [
            "2s 5h 9d Jc Ks",   # high card
            "2s 2h 9d Jc Ks",   # pair
            "2s 2h 9d 9c Ks",   # two pair
            "2s 2h 2d Jc Ks",   # trips
            "5s 6h 7d 8c 9s",   # straight
            "2s 5s 9s Js Ks",   # flush
            "2s 2h 2d Jc Js",   # full house
            "2s 2h 2d 2c Ks",   # quads
            "5s 6s 7s 8s 9s",   # straight flush
        ]
        scores = [score(h) for h in ladder]
        self.assertEqual(scores, sorted(scores))
        self.assertEqual([int(category(s)) for s in scores], list(range(9)))

    def test_wheel_is_lowest_straight(self):
        wheel = score("As 2h 3d 4c 5s")
        six_high = score("2s 3h 4d 5c 6s")
        broadway = score("Ts Jh Qd Kc As")
        self.assertLess(wheel, six_high)
        self.assertLess(six_high, broadway)
        self.assertEqual(int(category(wheel)), 4)

    def test_wheel_straight_flush_and_royal(self):
        self.assertLess(score("As 2s 3s 4s 5s"), score("Ts Js Qs Ks As"))
        self.assertEqual(int(category(score("As 2s 3s 4s 5s"))), 8)

    def test_kickers_decide(self):
        self.assertGreater(score("As Ah Kd 7c 2s"), score("As Ah Qd 7c 2s"))
        self.assertGreater(score("As Ah Kd 7c 3s"), score("As Ah Kd 7c 2s"))

    def test_same_hand_different_suits_ties(self):
        self.assertEqual(score("As Kh 9d 7c 3s"), score("Ah Kd 9c 7s 3h"))

    def test_seven_card_cases(self):
        # best 5 of 7 picks the straight, ignoring the pair
        self.assertEqual(int(category(score("5s 6h 7d 8c 9s 9h 2d"))), 4)
        # two trips = full house
        self.assertEqual(int(category(score("Ks Kh Kd 4c 4s 4h 2d"))), 6)
        # three pairs = two pair, kicker is the best remaining card (the third pair's rank)
        a = score("As Ah Kd Kc 9s 9h 2d")
        b = score("As Ah Kd Kc 9s 2h 3d")   # same kicker (9): tie
        c = score("As Ah Kd Kc 8s 2h 3d")   # lower kicker
        self.assertEqual(int(category(a)), 2)
        self.assertEqual(a, b)
        self.assertGreater(a, c)
        # flush beats a straight present in the same 7 cards
        self.assertEqual(int(category(score("2s 5s 9s Js Ks 6h 7d"))), 5)
        # straight flush hidden among 7 cards
        self.assertEqual(int(category(score("5s 6s 7s 8s 9s 9h 9d"))), 8)
        # quads with a pair on the side use the best kicker
        self.assertGreater(score("Ks Kh Kd Kc As 2h 2d"), score("Ks Kh Kd Kc Qs 2h 2d"))

    def test_showdown(self):
        board = cards.parse_many("2s 7h 9d Jc Ks")
        aa = cards.parse_many("As Ah")
        qq = cards.parse_many("Qs Qh")
        self.assertEqual(int(showdown(aa, qq, board)), 1)
        self.assertEqual(int(showdown(qq, aa, board)), -1)
        # both play the board
        board2 = cards.parse_many("As Ks Qs Js Ts")
        self.assertEqual(int(showdown(cards.parse_many("2h 3h"), cards.parse_many("2d 3d"), board2)), 0)

    def test_batch_shapes(self):
        x = np.array([cards.parse_many("2s 5h 9d Jc Ks"), cards.parse_many("2s 2h 9d Jc Ks")])
        self.assertEqual(eval_hands(x).shape, (2,))
        self.assertEqual(eval_hands(x.reshape(1, 2, 5)).shape, (1, 2))


class TestAgainstReference(unittest.TestCase):
    def test_five_card_category_totals(self):
        """All 2,598,960 five-card hands: classic category counts."""
        combos = np.array(list(itertools.combinations(range(52), 5)), dtype=np.int64)
        cats = category(eval_hands(combos))
        counts = np.bincount(cats, minlength=9).tolist()
        self.assertEqual(counts, [1302540, 1098240, 123552, 54912, 10200, 5108, 3744, 624, 40])

    def test_seven_card_matches_best_of_21(self):
        rng = np.random.default_rng(7)
        n = 3000
        hands = np.argsort(rng.random((n, 52)), axis=1)[:, :7]
        ours = eval_hands(hands)
        ref = [ref_best7(tuple(int(c) for c in h)) for h in hands]
        # same category for every hand
        self.assertEqual(category(ours).tolist(), [r[0] for r in ref])
        # same ordering / ties for every pair of hands (sampled neighbours + shuffled partners)
        perm = rng.permutation(n)
        for i, j in zip(range(n), perm):
            exp = (ref[i] > ref[j]) - (ref[i] < ref[j])
            got = int(np.sign(ours[i] - ours[j]))
            self.assertEqual(got, exp, (hands[i], hands[j]))

    def test_five_and_six_card_inputs(self):
        rng = np.random.default_rng(3)
        for k in (5, 6):
            hands = np.argsort(rng.random((500, 52)), axis=1)[:, :k]
            ours = eval_hands(hands)
            ref = [max(ref_rank5(h) for h in itertools.combinations(map(int, row), 5)) for row in hands]
            self.assertEqual(category(ours).tolist(), [r[0] for r in ref])


if __name__ == "__main__":
    unittest.main()
