import unittest
from unittest import mock

import numpy as np

from pokerai import cards, engine, hand_range, learning
from pokerai.agents import make_agent
from pokerai.buckets import bucket
from pokerai.cards import COMBOS
from pokerai.engine import CALL, FOLD, RAISE, Event
from pokerai.match import HandRecord, play_hand
from pokerai.models import LearnedModel, load_p_default, total_variation
from pokerai.opponents import SimOpponent, p_true

BOARD = tuple(cards.parse_many("Kh 8c 3d 2s 5h"))
MY_HOLE = tuple(cards.parse_many("As Ad"))


def soft_record():
    # V3 11.6: opponent checks the flop, calls our flop bet, folds to our turn bet (cards hidden)
    return HandRecord(me=0, my_hole=MY_HOLE, board=BOARD[:4],
                      opp_events=(Event(1, 1, CALL, 0, False), Event(1, 1, CALL, 1, False),
                                  Event(1, 2, FOLD, 1, False)), opp_hole=None)


class TestSoftUpdate(unittest.TestCase):
    def test_v3_soft_example(self):
        # V3 keeps the bucket fixed across streets; emulate that with a board-independent bucket map
        # balanced: the 1035 combos live at the end of the hand get buckets round-robin (207 each)
        rec = soft_record()
        live = ~np.isin(COMBOS, list(rec.my_hole) + list(rec.board)).any(axis=1)
        fixed = np.zeros(1326, dtype=np.int64)
        fixed[live] = np.arange(live.sum()) % 5
        fake = lambda board, n=None: np.where(np.isin(COMBOS, list(board)).any(axis=1), -1, fixed)
        with mock.patch.object(learning, "bucket_all", fake):
            obs = learning.observations(load_p_default(), soft_record())
        self.assertEqual(len(obs), 3)
        np.testing.assert_allclose(obs[2][1], (0.352, 0.410, 0.208, 0.027, 0.002), atol=0.003)
        for _, w, _ in obs:
            self.assertAlmostEqual(w.sum(), 1.0)

    def test_v3_soft_row_example(self):
        # VW row real counts 4 / 1 / 0, then the hidden fold adds 0.352 -> .725/.255/.020 -> .734/.246/.019
        m = LearnedModel(load_p_default(), alpha=5)
        m.counts[1, 0] = (4, 1, 0)
        m._cache = None
        np.testing.assert_allclose(m.probs(1, 0), (0.725, 0.255, 0.020), atol=5e-4)
        m.add(1, np.array([0.352, 0, 0, 0, 0]), FOLD)
        np.testing.assert_allclose(m.probs(1, 0), (0.734, 0.246, 0.019), atol=5e-4)

    def test_soft_real_buckets_each_decision_adds_one(self):
        m = LearnedModel(load_p_default(), alpha=5)
        n = learning.update(m, soft_record())
        self.assertEqual(n, 3)
        self.assertAlmostEqual(m.num_observations(), 3.0)
        # the fold was observed facing a bet on the turn: counted in situation 1, action fold
        self.assertAlmostEqual(m.counts[1, :, FOLD].sum(), 1.0)
        # a fold to a bet mostly teaches about weak hands
        w = m.counts[1, :, FOLD]
        self.assertGreater(w[0] + w[1], w[3] + w[4])

    def test_soft_uses_model_from_before_the_hand(self):
        m = LearnedModel(load_p_default(), alpha=5)
        m.counts[:] = np.random.default_rng(0).random(m.counts.shape) * 3
        m._cache = None
        before = m.copy()
        expected = learning.observations(before, soft_record())
        learning.update(m, soft_record())
        delta = m.counts - before.counts
        manual = np.zeros_like(delta)
        for s, w, a in expected:
            manual[s, :, a] += w
        np.testing.assert_allclose(delta, manual)


class TestHardUpdate(unittest.TestCase):
    def test_hard_uses_real_bucket_per_street(self):
        opp_hole = tuple(cards.parse_many("9h 9d"))
        rec = HandRecord(me=0, my_hole=MY_HOLE, board=BOARD, opp_hole=opp_hole,
                         opp_events=(Event(1, 0, CALL, 1, False), Event(1, 1, RAISE, 0, False),
                                     Event(1, 3, CALL, 2, False)))
        m = LearnedModel(load_p_default(), alpha=5)
        self.assertEqual(learning.update(m, rec), 3)
        k_pre, k_flop, k_river = (bucket(opp_hole, BOARD[:n]) for n in (0, 3, 5))
        self.assertEqual(m.counts[1, k_pre, CALL], 1.0)
        self.assertEqual(m.counts[0, k_flop, RAISE], 1.0)
        self.assertEqual(m.counts[2, k_river, CALL], 1.0)
        self.assertAlmostEqual(m.num_observations(), 3.0)

    def test_hard_only_mode_skips_hidden_hands(self):
        m = LearnedModel(load_p_default(), alpha=5)
        self.assertEqual(learning.update(m, soft_record(), mode="hard_only"), 0)
        self.assertEqual(m.num_observations(), 0.0)


class TestAgentLearning(unittest.TestCase):
    def test_frozen_copy_does_not_learn_and_is_independent(self):
        agent = make_agent("adaptive", seed=1, mc_samples=50)
        opp = SimOpponent(p_true("station"), seed=2)
        rng = np.random.default_rng(3)
        for i in range(20):
            play_hand(engine.make_deal(rng), i % 2, (agent, opp))
        learned = agent.model.counts.copy()
        self.assertGreater(learned.sum(), 0)
        frozen = agent.frozen_copy(seed=9)
        for i in range(20):
            play_hand(engine.make_deal(rng), i % 2, (frozen, opp))
        np.testing.assert_array_equal(frozen.model.counts, learned)
        np.testing.assert_array_equal(agent.model.counts, learned)
        self.assertFalse(frozen.learning)

    def test_other_agents_never_learn(self):
        for kind in ("generic", "minimax"):
            agent = make_agent(kind, seed=1, mc_samples=50)
            before = agent.model.table().copy()
            opp = SimOpponent(p_true("lag"), seed=2)
            rng = np.random.default_rng(3)
            for i in range(10):
                play_hand(engine.make_deal(rng), i % 2, (agent, opp))
            np.testing.assert_array_equal(agent.model.table(), before)

    def test_learning_moves_toward_p_true(self):
        """End to end: after 300 hands vs a Calling Station, P_learned is closer to its P_true than
        P_default is, on the rows the opponent actually visited."""
        agent = make_agent("adaptive", seed=1, mc_samples=50)
        target = p_true("station")
        opp = SimOpponent(target, seed=2)
        rng = np.random.default_rng(4)
        for i in range(300):
            play_hand(engine.make_deal(rng), i % 2, (agent, opp))
        visits = agent.model.counts.sum(axis=-1)
        d_learned = total_variation(agent.model, target, visits)
        d_default = total_variation(load_p_default(), target, visits)
        self.assertLess(d_learned, d_default * 0.8, (d_learned, d_default))


if __name__ == "__main__":
    unittest.main()
