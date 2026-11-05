import unittest
from unittest import mock

import numpy as np

from pokerai import cards, engine, expectimax
from pokerai.agents import make_agent
from pokerai.engine import CALL, FOLD, RAISE
from pokerai.match import play_hand
from pokerai.models import load_p_default
from pokerai.opponents import TEST_TYPES, SimOpponent, p_true


class FakeRange:
    """Range stand-in with fixed reaction probabilities and a tag per branch (V3 section 14)."""

    def __init__(self, tag):
        self.w = tag

    def response_probs(self, model, sit, cap, buckets):
        return np.array([0.45, 0.40, 0.15])

    def branch(self, model, sit, cap, r, buckets):
        return FakeRange({CALL: "call", RAISE: "reraise", FOLD: "fold"}[r])


P_WIN = {"root": 0.52, "call": 0.38, "reraise": 0.27}


def v3_spot():
    # flop, pot 20, opponent bet 8: our contrib 6, theirs 14; we are seat 0 (button) to act.
    return engine.Public(button=0, street=1, board=tuple(cards.parse_many("Kh 8c 3d")),
                         contrib=(6, 14), to_act=0, raises=1, acted=(False, True), folded=-1,
                         round_over=False, history=())


class TestV3WorkedExample(unittest.TestCase):
    def test_ace_king_example(self):
        with mock.patch.object(engine, "RAISE_UNIT", 8), mock.patch.object(engine, "MAX_RAISES", 3), \
             mock.patch.object(expectimax, "equity", lambda hole, board, w, n, rng: P_WIN[w]):
            search = expectimax.Expectimax(model=load_p_default(), mode="expectimax")
            values = search.action_values(cards.parse_many("As Kd"), v3_spot(), FakeRange("root"))
        self.assertAlmostEqual(values[FOLD], 0.0)
        self.assertAlmostEqual(values[CALL], 0.52 * 28 - 8)                       # +6.56
        reraise_branch = max(-16.0, 0.27 * 60 - 24)                               # -7.8 (V3 rounds to -8)
        expected = 0.45 * 20 + 0.40 * (0.38 * 44 - 16) + 0.15 * reraise_branch    # ~ +8.1
        self.assertAlmostEqual(values[RAISE], expected)
        self.assertAlmostEqual(values[RAISE], 8.118, places=3)
        # reusing the root win chance for the call branch would inflate EV(raise) (V3: ~ +10.5)
        inflated = 0.45 * 20 + 0.40 * (0.52 * 44 - 16) + 0.15 * reraise_branch
        self.assertGreater(inflated, 10.5)

    def test_minimax_takes_worst_response(self):
        with mock.patch.object(engine, "RAISE_UNIT", 8), mock.patch.object(engine, "MAX_RAISES", 3), \
             mock.patch.object(expectimax, "equity", lambda hole, board, w, n, rng: P_WIN[w]):
            search = expectimax.Expectimax(model=load_p_default(), mode="minimax")
            values = search.action_values(cards.parse_many("As Kd"), v3_spot(), FakeRange("root"))
        self.assertAlmostEqual(values[RAISE], min(20, 0.38 * 44 - 16, max(-16.0, 0.27 * 60 - 24)))


class TestAgents(unittest.TestCase):
    def test_hopeless_hand_folds_river_bet(self):
        deal = engine.Deal(holes=(tuple(cards.parse_many("7c 2d")), tuple(cards.parse_many("As Ah"))),
                           board=tuple(cards.parse_many("Ks Qs Jh 9h 4c")))
        pub = engine.start(0)
        for a in (CALL, CALL):
            pub = engine.apply_action(pub, a)
        for _ in range(3):
            pub = engine.next_street(pub, deal)
            if pub.street < 3:
                pub = engine.apply_action(engine.apply_action(pub, CALL), CALL)
        pub = engine.apply_action(pub, RAISE)                 # opponent (seat 1) bets the river
        agent = make_agent("generic", seed=1)
        self.assertEqual(agent.act(engine.view(pub, deal, 0)), FOLD)

    def test_nuts_raise_river_bet(self):
        deal = engine.Deal(holes=(tuple(cards.parse_many("As Ts")), tuple(cards.parse_many("7c 2d"))),
                           board=tuple(cards.parse_many("Ks Qs Js 9h 4c")))
        pub = engine.start(0)
        for a in (CALL, CALL):
            pub = engine.apply_action(pub, a)
        for _ in range(3):
            pub = engine.next_street(pub, deal)
            if pub.street < 3:
                pub = engine.apply_action(engine.apply_action(pub, CALL), CALL)
        pub = engine.apply_action(pub, RAISE)
        agent = make_agent("generic", seed=1)
        self.assertEqual(agent.act(engine.view(pub, deal, 0)), RAISE)
        self.assertGreater(agent.last_values[RAISE], agent.last_values[CALL])

    def test_minimax_values_never_exceed_expectimax(self):
        rng = np.random.default_rng(4)
        for _ in range(5):
            deal = engine.make_deal(rng)
            pub = engine.start(0)
            g, m = make_agent("generic", seed=2), make_agent("minimax", seed=2)
            g.act(engine.view(pub, deal, 0)); m.act(engine.view(pub, deal, 0))
            for a in g.last_values:
                self.assertLessEqual(m.last_values[a], g.last_values[a] + 0.6)   # MC noise margin

    def test_all_agents_play_full_hands_against_all_opponents(self):
        rng = np.random.default_rng(8)
        for t in TEST_TYPES:
            for kind in ("minimax", "generic", "adaptive", "reference"):
                agent = make_agent(kind, seed=3, mc_samples=100, p_true_model=p_true(t))
                opp = SimOpponent(p_true(t), seed=4)
                for i in range(3):
                    res = play_hand(engine.make_deal(rng), i % 2, (agent, opp))
                    self.assertEqual(sum(res.payoffs), 0)

    def test_reproducible_with_same_seed(self):
        def run():
            rng = np.random.default_rng(9)
            agent, opp = make_agent("generic", seed=5, mc_samples=100), SimOpponent(p_true("lag"), seed=6)
            return [play_hand(engine.make_deal(rng), i % 2, (agent, opp)).payoffs for i in range(5)]
        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
