import ast
import os
import unittest

import numpy as np

from experiments import harness
from pokerai.agents import make_agent
from pokerai.opponents import p_true
from pokerai.stats import bootstrap_diff_ci, bootstrap_mean_ci

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def tiny_cfg():
    cfg = harness.load_config()
    cfg.update({"mc_samples": 50, "learning_hands": 10, "test_point_step": 5, "test_deals": 4})
    return cfg


class TestStats(unittest.TestCase):
    def test_ci_contains_mean_and_shrinks(self):
        rng = np.random.default_rng(0)
        x = rng.normal(1.0, 5.0, size=(5, 400))
        m, lo, hi = bootstrap_mean_ci(x, 500)
        self.assertLess(lo, m)
        self.assertLess(m, hi)
        self.assertLess(abs(m - 1.0), 0.4)
        m2, lo2, hi2 = bootstrap_mean_ci(x[:, :100], 500)
        self.assertGreater(hi2 - lo2, hi - lo)

    def test_paired_difference(self):
        rng = np.random.default_rng(1)
        luck = rng.normal(0, 10, size=300)                 # shared deal luck cancels in a paired test
        a, b = luck + 1.0, luck
        m, lo, hi = bootstrap_diff_ci(a, b, 500)
        self.assertAlmostEqual(m, 1.0)
        self.assertGreater(lo, 0.9)
        self.assertEqual(bootstrap_diff_ci(a, a, 200), (0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            bootstrap_diff_ci(a, b[:10])


class TestHarness(unittest.TestCase):
    def test_seed_families_and_deals(self):
        cfg = tiny_cfg()
        self.assertEqual(harness.seed(cfg, "test", 1), harness.seed(cfg, "test", 1))
        self.assertNotEqual(harness.seed(cfg, "test", 1), harness.seed(cfg, "learn", 1))
        a = harness.make_deals(cfg, "test", 5, "station")
        self.assertEqual(a, harness.make_deals(cfg, "test", 5, "station"))
        self.assertNotEqual(a, harness.make_deals(cfg, "learn", 5, "station"))

    def test_swap_holes(self):
        d = harness.make_deals(tiny_cfg(), "test", 1, "x")[0]
        s = harness.swap_holes(d)
        self.assertEqual(s.holes, (d.holes[1], d.holes[0]))
        self.assertEqual(s.board, d.board)

    def test_evaluate_is_reproducible_and_needs_frozen_agent(self):
        cfg = tiny_cfg()
        deals = harness.make_deals(cfg, "test", 4, "station")
        g = make_agent("generic", mc_samples=50)
        a = harness.evaluate(cfg, g, p_true("station"), deals)
        b = harness.evaluate(cfg, make_agent("generic", mc_samples=50), p_true("station"), deals)
        np.testing.assert_array_equal(a, b)
        with self.assertRaises(ValueError):
            harness.evaluate(cfg, make_agent("adaptive", mc_samples=50), p_true("station"), deals)

    def test_learning_schedule_shape_and_zero_point(self):
        cfg = tiny_cfg()
        deals = harness.make_deals(cfg, "test", 4, "station")
        res = harness.learning_schedule(cfg, "station", 0, deals)
        self.assertEqual(res.hands, [0, 5, 10])
        self.assertEqual(len(res.chips), 3)
        self.assertEqual(len(res.chips[0]), 4)
        self.assertEqual(len(res.learning_block_chips), 2)
        self.assertGreater(np.sum(res.counts), 0)
        # 0-hands point = the generic agent on the same deals (same random numbers)
        generic = harness.static_agent_results(cfg, "generic", "station", deals)
        np.testing.assert_allclose(res.chips[0], generic)


class TestNoPTrueLeak(unittest.TestCase):
    def test_learning_side_never_imports_opponents(self):
        """P_true lives in pokerai/opponents.py; the learning agent's modules must not import it."""
        for mod in ("agents", "expectimax", "hand_range", "learning", "models", "montecarlo", "buckets"):
            with open(os.path.join(ROOT, "pokerai", mod + ".py")) as fh:
                tree = ast.parse(fh.read())
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    self.assertNotIn("opponents", node.module or "", f"{mod} imports {node.module}")
                elif isinstance(node, ast.Import):
                    for n in node.names:
                        self.assertNotIn("opponents", n.name, mod)


if __name__ == "__main__":
    unittest.main()
