import unittest

import numpy as np

from pokerai import cards, engine
from pokerai.models import LearnedModel, load_p_default, total_variation
from pokerai.opponents import DEV_TYPES, TEST_TYPES, SimOpponent, p_true

V3_FACING = {  # V3 section 9.2 (Fold / Call / Raise %, rounded)
    "nit": [(90, 9, 1), (70, 29, 1), (35, 62, 3), (10, 76, 14), (1, 69, 30)],
    "tag": [(90, 8, 2), (70, 26, 4), (35, 52, 13), (10, 45, 45), (1, 29, 70)],
    "station": [(50, 48, 2), (30, 68, 2), (10, 86, 4), (2, 83, 15), (1, 69, 30)],
    "lag": [(50, 38, 12), (30, 60, 10), (10, 72, 18), (2, 49, 49), (1, 29, 70)],
}
V3_BET = {"nit": [3, 3, 10, 30, 50], "tag": [21, 15, 40, 75, 90],
          "station": [5, 5, 10, 30, 50], "lag": [35, 25, 40, 75, 90]}


def all_models():
    return [load_p_default()] + [p_true(t) for t in TEST_TYPES + DEV_TYPES]


class TestTables(unittest.TestCase):
    def test_rows_are_distributions_over_legal_actions(self):
        for m in all_models():
            t = m.table()
            np.testing.assert_allclose(t.sum(axis=-1), 1.0)
            self.assertTrue(np.all(t[0, :, 0] == 0.0), m.name)          # no fold when nobody bet
            self.assertTrue(np.all(t >= 0))

    def test_p_true_floor(self):
        for name in TEST_TYPES:
            t = p_true(name).table()
            self.assertTrue(np.all(t[1:] >= 0.0099))
            self.assertTrue(np.all(t[0, :, 1:] >= 0.0099))

    def test_p_true_matches_v3_tables(self):
        for name in TEST_TYPES:
            t = p_true(name).table()
            for k in range(5):
                np.testing.assert_allclose(100 * t[1, k], V3_FACING[name][k], atol=1.01,
                                           err_msg=f"{name} bucket {k}")
                self.assertAlmostEqual(100 * t[0, k, 2], V3_BET[name][k], delta=0.6)

    def test_v3_river_example(self):
        # Calling Station, W hand, facing a bet on the river, no earlier raise: 57.2 / 40.8 / 2
        np.testing.assert_allclose(100 * p_true("station").table()[2, 1], (57.2, 40.8, 2.1), atol=0.15)

    def test_reraise_adjustments(self):
        t = p_true("lag").table()
        self.assertGreater(t[3, 0, 0], t[1, 0, 0])      # weak hands fold more to a re-raise
        self.assertLess(t[3, 2, 2], t[1, 2, 2])         # medium hands raise less
        np.testing.assert_allclose(t[3, 4], t[1, 4])     # very strong unchanged

    def test_cap_removes_raise(self):
        m = p_true("tag")
        p = m.probs(3, 2, cap=True)
        self.assertEqual(p[2], 0.0)
        self.assertAlmostEqual(p.sum(), 1.0)
        base = m.probs(3, 2)
        self.assertAlmostEqual(p[0] / p[1], base[0] / base[1])

    def test_p_default_matches_v3(self):
        t = load_p_default().table()
        np.testing.assert_allclose(t[1, 2], (0.20, 0.68, 0.12))
        np.testing.assert_allclose(t[4, 4], (0.01, 0.44, 0.55))
        np.testing.assert_allclose(t[0, 3], (0.0, 0.40, 0.60))
        for s in range(2, 5):
            np.testing.assert_allclose(t[s], t[1])

    def test_styles_differ_as_intended(self):
        nit, station = p_true("nit").table(), p_true("station").table()
        self.assertGreater(nit[1, 2, 0], station[1, 2, 0])     # Medium facing a bet: nit folds more
        tag, lag = p_true("tag").table(), p_true("lag").table()
        self.assertLess(tag[1, 0, 0] - lag[1, 0, 0], 0.5)
        self.assertGreater(lag[1, 0, 2], nit[1, 0, 2])

    def test_prob_matrix_blocked_rows_zero(self):
        m = load_p_default()
        out = m.prob_matrix(1, False, np.array([0, -1, 4]))
        np.testing.assert_allclose(out[1], 0.0)
        np.testing.assert_allclose(out[2], m.probs(1, 4))


class TestLearnedModel(unittest.TestCase):
    def test_starts_equal_to_prior(self):
        pd = load_p_default()
        np.testing.assert_allclose(LearnedModel(pd, 5).table(), pd.table())

    def test_v3_hard_update_example(self):
        # V3 11.5: bucket S, facing a bet, no earlier raise, not river; alpha = 5;
        # observed 0 folds, 2 calls, 1 raise -> P(raise) = (1.65 + 1) / (5 + 3) = 0.331
        m = LearnedModel(load_p_default(), alpha=5)
        one_s = np.eye(5)[3]
        for a in (1, 1, 2):
            m.add(1, one_s, a)
        self.assertAlmostEqual(m.probs(1, 3)[2], 0.33125)
        raised = m.copy(); raised.add(1, one_s, 2)
        called = m.copy(); called.add(1, one_s, 1)
        self.assertAlmostEqual(raised.probs(1, 3)[2], (1.65 + 2) / 9)    # 0.406, goes up
        self.assertAlmostEqual(called.probs(1, 3)[2], (1.65 + 1) / 9)    # 0.294, goes down
        self.assertAlmostEqual(m.probs(1, 3)[2], 0.33125)                # copy is independent

    def test_rows_stay_normalized_and_converge(self):
        target = p_true("station")
        m = LearnedModel(load_p_default(), alpha=5)
        rng = np.random.default_rng(0)
        for _ in range(4000):
            s, k = int(rng.integers(5)), int(rng.integers(5))
            a = int(rng.choice(3, p=target.probs(s, k)))
            m.add(s, np.eye(5)[k], a)
        np.testing.assert_allclose(m.table().sum(axis=-1), 1.0)
        self.assertLess(total_variation(m, target), 0.05)
        self.assertGreater(total_variation(load_p_default(), target), 0.15)

    def test_soft_weights(self):
        m = LearnedModel(load_p_default(), alpha=5)
        w = np.array([0.10, 0.35, 0.30, 0.20, 0.05])                     # V3 11.3 example
        m.add(1, w, 0)
        np.testing.assert_allclose(m.counts[1, :, 0], w)
        self.assertAlmostEqual(m.num_observations(), 1.0)

    def test_large_alpha_keeps_prior(self):
        pd = load_p_default()
        m = LearnedModel(pd, alpha=1e9)
        for _ in range(100):
            m.add(1, np.eye(5)[0], 2)
        np.testing.assert_allclose(m.table(), pd.table(), atol=1e-6)


class TestSimOpponent(unittest.TestCase):
    def test_reproducible_and_legal(self):
        deal = engine.Deal(holes=(tuple(cards.parse_many("As Ah")), tuple(cards.parse_many("7c 2d"))),
                           board=tuple(cards.parse_many("2c 7d 9h Jc 3s")))
        pub = engine.start(0)
        for name in TEST_TYPES:
            a = [SimOpponent(p_true(name), seed=1).act(engine.view(pub, deal, 0)) for _ in range(3)]
            self.assertEqual(len(set(a)), 1)
            self.assertIn(a[0], engine.legal_actions(pub))

    def test_action_frequencies_follow_table(self):
        deal = engine.Deal(holes=(tuple(cards.parse_many("As Ah")), tuple(cards.parse_many("7c 2d"))),
                           board=tuple(cards.parse_many("2c 7d 9h Jc 3s")))
        pub = engine.start(0)          # seat 0 = small blind, AA pre-flop = bucket VS, facing the blind
        opp = SimOpponent(p_true("nit"), seed=3)
        acts = np.bincount([opp.act(engine.view(pub, deal, 0)) for _ in range(5000)], minlength=3) / 5000
        np.testing.assert_allclose(acts, p_true("nit").probs(1, 4), atol=0.02)


if __name__ == "__main__":
    unittest.main()
