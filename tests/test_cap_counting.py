"""Cap-corrected counting (PROJECT_PLAN section 16, E7 finding): decisions at the raise cap are
forced fold/call choices and must not lower the learned raise share."""

import unittest

import numpy as np

from pokerai import cards, engine
from pokerai.engine import CALL, FOLD, RAISE, Event
from pokerai.learning import update
from pokerai.match import HandRecord
from pokerai.models import LearnedModel, load_p_default

TRUE = np.array([0.01, 0.44, 0.55])           # P_default, facing a re-raise, Very Strong


def fill(model, rng, n_free, n_cap, mode):
    for _ in range(n_free):
        model.add(3, np.eye(5)[4], int(rng.choice(3, p=TRUE)))
    cond = TRUE[:2] / TRUE[:2].sum()
    for _ in range(n_cap):
        a = int(rng.choice(2, p=cond))
        if mode == "v3":
            model.add(3, np.eye(5)[4], a)
        else:
            model.add_cap(3, np.eye(5)[4], a)


class TestEstimator(unittest.TestCase):
    def test_no_cap_data_is_unchanged(self):
        m = LearnedModel(load_p_default(), 20)
        m.add(1, np.eye(5)[2], CALL)
        expected = (20 * load_p_default().table() + m.counts) / (20 + m.counts.sum(-1, keepdims=True))
        np.testing.assert_array_equal(m.table(), expected)

    def test_v3_counting_is_biased_ratio_is_not(self):
        v3, ratio = LearnedModel(load_p_default(), 1), LearnedModel(load_p_default(), 1)
        fill(v3, np.random.default_rng(1), 3000, 3000, "v3")
        fill(ratio, np.random.default_rng(1), 3000, 3000, "ratio")
        self.assertLess(v3.probs(3, 4)[RAISE], 0.35)                     # pulled far below 0.55
        self.assertAlmostEqual(ratio.probs(3, 4)[RAISE], 0.55, delta=0.02)
        np.testing.assert_allclose(ratio.table().sum(-1), 1.0)
        # fold:call split still learned from both kinds of decision
        p = ratio.probs(3, 4)
        self.assertAlmostEqual(p[FOLD] / p[CALL], TRUE[0] / TRUE[1], delta=0.01)

    def test_cap_prediction_uses_fold_call_split(self):
        m = LearnedModel(load_p_default(), 5)
        m.add_cap(3, np.eye(5)[4], FOLD)
        p = m.probs(3, 4, cap=True)
        self.assertEqual(p[RAISE], 0.0)
        self.assertAlmostEqual(p.sum(), 1.0)
        with self.assertRaises(ValueError):
            m.add_cap(3, np.eye(5)[4], RAISE)

    def test_update_routes_cap_events(self):
        hole = tuple(cards.parse_many("9h 9d"))
        rec = HandRecord(me=0, my_hole=tuple(cards.parse_many("As Ad")), board=(), opp_hole=hole,
                         opp_events=(Event(1, 0, RAISE, 1, False), Event(1, 0, CALL, 3, True)))
        for mode, cap_total, normal_total in (("v3", 0, 2), ("ratio", 1, 1), ("skip", 0, 1)):
            m = LearnedModel(load_p_default(), 5)
            n = update(m, rec, cap_counting=mode)
            self.assertEqual(m.cap_counts.sum(), cap_total, mode)
            self.assertEqual(m.counts.sum(), normal_total, mode)
            self.assertEqual(n, normal_total + cap_total, mode)

    def test_copy_and_fade_include_cap_counts(self):
        m = LearnedModel(load_p_default(), 5)
        m.add_cap(3, np.eye(5)[4], CALL)
        c = m.copy()
        m.fade(0.5)
        self.assertEqual(c.cap_counts.sum(), 1.0)
        self.assertEqual(m.cap_counts.sum(), 0.5)


if __name__ == "__main__":
    unittest.main()
