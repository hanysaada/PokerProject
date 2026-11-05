"""The number of buckets is a parameter (lecturer's suggestion). B = 5 must reproduce V3 exactly;
other B use the interpolation rule documented in models.interp_buckets."""

import unittest

import numpy as np

from experiments import harness
from pokerai import buckets, engine
from pokerai.agents import make_agent
from pokerai.match import play_hand
from pokerai.models import interp_buckets, load_p_default
from pokerai.opponents import TEST_TYPES, SimOpponent, p_true


class BucketCountCase(unittest.TestCase):
    def tearDown(self):
        buckets.set_num_buckets(5)


class TestInterpolation(BucketCountCase):
    def test_identity_for_five(self):
        v = np.array([0.1, 0.3, 0.65, 0.9, 1.0])
        np.testing.assert_allclose(interp_buckets(v, 5), v)

    def test_monotone_and_clamped(self):
        v = np.array([0.1, 0.3, 0.65, 0.9, 1.0])
        for n in (2, 3, 7, 10):
            x = interp_buckets(v, n)
            self.assertEqual(len(x), n)
            self.assertTrue(np.all(np.diff(x) >= 0))
            self.assertGreaterEqual(x.min(), 0.1)
            self.assertLessEqual(x.max(), 1.0)


class TestTablesForOtherCounts(BucketCountCase):
    def test_shapes_and_normalization(self):
        for n in (3, 7):
            for m in [load_p_default(num_buckets=n)] + [p_true(t, num_buckets=n) for t in TEST_TYPES]:
                t = m.table()
                self.assertEqual(t.shape, (5, n, 3))
                np.testing.assert_allclose(t.sum(axis=-1), 1.0)
                self.assertTrue(np.all(t[0, :, 0] == 0))
                # stronger buckets fold less to a bet
                self.assertTrue(np.all(np.diff(t[1, :, 0]) <= 1e-12), m.name)

    def test_default_count_follows_setting(self):
        buckets.set_num_buckets(7)
        self.assertEqual(load_p_default().table().shape, (5, 7, 3))
        self.assertEqual(p_true("nit").table().shape, (5, 7, 3))

    def test_five_unchanged(self):
        np.testing.assert_allclose(p_true("tag", num_buckets=5).table(), p_true("tag").table())


class TestBucketsForOtherCounts(BucketCountCase):
    def test_equal_shares(self):
        rng = np.random.default_rng(5)
        for n in (3, 7):
            buckets.set_num_buckets(n)
            for n_cards, n_boards in ((0, 1), (5, 200)):
                counts = np.zeros(n)
                for _ in range(n_boards):
                    b = buckets.bucket_all(rng.choice(52, size=n_cards, replace=False))
                    self.assertTrue(b.max() < n)
                    counts += np.bincount(b[b >= 0], minlength=n)
                share = counts / counts.sum()
                np.testing.assert_allclose(share, 1 / n, atol=0.05 if n_cards else 0.04, err_msg=str((n, n_cards)))

    def test_more_buckets_refine_fewer(self):
        """Ordering is consistent: a hand in a higher 3-bucket never has a lower 7-bucket position."""
        board = (3, 17, 29, 40, 51)
        buckets.set_num_buckets(3)
        b3 = buckets.bucket_all(board).copy()
        buckets.set_num_buckets(7)
        b7 = buckets.bucket_all(board).copy()
        ok = b3 >= 0
        for k in range(2):
            self.assertLessEqual(b7[ok][b3[ok] == k].max(), b7[ok][b3[ok] == k + 1].min())


class TestEndToEnd(BucketCountCase):
    def test_agents_and_learning_with_three_buckets(self):
        cfg = harness.load_config()
        cfg.update({"num_buckets": 3, "mc_samples": 50, "learning_hands": 10, "test_point_step": 5,
                    "test_deals": 3})
        deals = harness.make_deals(cfg, "test", 3, "station")
        res = harness.learning_schedule(cfg, "station", 0, deals)
        self.assertEqual(np.array(res.counts).shape, (5, 3, 3))
        self.assertEqual(res.hands, [0, 5, 10])

    def test_all_agents_play_with_seven_buckets(self):
        buckets.set_num_buckets(7)
        rng = np.random.default_rng(1)
        for kind in ("minimax", "generic", "adaptive", "reference"):
            agent = make_agent(kind, seed=1, mc_samples=50, p_true_model=p_true("lag"))
            opp = SimOpponent(p_true("lag"), seed=2)
            for i in range(3):
                self.assertEqual(sum(play_hand(engine.make_deal(rng), i % 2, (agent, opp)).payoffs), 0)
        self.assertEqual(agent.model.table().shape, (5, 7, 3))


if __name__ == "__main__":
    unittest.main()


class TestAgentAndOpponentCountsDiffer(BucketCountCase):
    def test_opponent_five_agent_three(self):
        """Experiment 3 setup: the opponent keeps V3's 5-bucket P_true, the agent uses 3 buckets."""
        rng = np.random.default_rng(2)
        opp_model = p_true("station", num_buckets=5)
        agent = make_agent("adaptive", seed=1, mc_samples=50, num_buckets=3)
        self.assertEqual(agent.model.num_buckets, 3)
        self.assertEqual(opp_model.num_buckets, 5)
        opp = SimOpponent(opp_model, seed=3)
        for i in range(15):
            self.assertEqual(sum(play_hand(engine.make_deal(rng), i % 2, (agent, opp)).payoffs), 0)
        self.assertEqual(agent.model.counts.shape, (5, 3, 3))
        self.assertGreater(agent.model.num_observations(), 0)
        # the global setting was never touched
        self.assertEqual(buckets.num_buckets(), 5)

    def test_bucket_all_per_count(self):
        board = (3, 17, 29)
        self.assertEqual(int(buckets.bucket_all(board, 3).max()), 2)
        self.assertEqual(int(buckets.bucket_all(board, 7).max()), 6)
        self.assertEqual(int(buckets.bucket_all(board).max()), 4)
