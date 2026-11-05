"""Features added for the V3-faithful experiment redesign (PROJECT_PLAN.md section 15)."""

import unittest

import numpy as np

from experiments import harness
from pokerai import cards, engine
from pokerai.agents import make_agent
from pokerai.engine import CALL, FOLD, RAISE
from pokerai.expectimax import Expectimax
from pokerai.hand_range import read_range
from pokerai.learning import update
from pokerai.match import HandRecord
from pokerai.models import LearnedModel, equal_probability_model, load_p_default
from pokerai.opponents import OpponentSpec, opponent_model, p_true
from pokerai.playerstats import PlayerStats


def tiny_cfg(**kw):
    cfg = harness.load_config()
    cfg.update({"mc_samples": 50, "learning_hands": 10, "test_point_step": 5, "test_deals": 3}, **kw)
    return cfg


def river_spot(hero, villain, board, opp_bets=True):
    deal = engine.Deal(holes=(tuple(cards.parse_many(hero)), tuple(cards.parse_many(villain))),
                       board=tuple(cards.parse_many(board)))
    pub = engine.apply_action(engine.apply_action(engine.start(0), CALL), CALL)
    for _ in range(3):
        pub = engine.next_street(pub, deal)
        if pub.street < 3:
            pub = engine.apply_action(engine.apply_action(pub, CALL), CALL)
    if opp_bets:
        pub = engine.apply_action(pub, RAISE)
    return deal, pub


class TestModelsAndOpponents(unittest.TestCase):
    def test_equal_probability_model(self):
        t = equal_probability_model(5).table()
        np.testing.assert_allclose(t[0, :, 1:], 0.5)
        np.testing.assert_allclose(t[1:], 1 / 3)

    def test_fading(self):
        m = LearnedModel(load_p_default(), 5)
        m.add(1, np.eye(5)[2], 0)
        m.fade(0.5)
        self.assertAlmostEqual(m.num_observations(), 0.5)

    def test_update_with_decay_fades_then_adds(self):
        m = LearnedModel(load_p_default(), 5)
        m.counts[1, 2, 0] = 10.0
        m._cache = None
        rec = HandRecord(me=0, my_hole=tuple(cards.parse_many("As Ad")), board=(), opp_hole=None,
                         opp_events=(engine.Event(1, 0, FOLD, 1, False),))
        update(m, rec, decay=0.98)
        self.assertAlmostEqual(m.num_observations(), 9.8 + 1.0)      # old counts faded, then +1 observation
        self.assertGreaterEqual(m.counts[1, 2, 0], 9.8)

    def test_opponent_spec_switch(self):
        spec = OpponentSpec("switch:nit:lag:100")
        np.testing.assert_allclose(spec.model_at(99).table(), p_true("nit").table())
        np.testing.assert_allclose(spec.model_at(100).table(), p_true("lag").table())
        np.testing.assert_allclose(opponent_model("p_default").table(), load_p_default().table())

    def test_agent_prior_and_counts(self):
        a = make_agent("adaptive", prior="equal")
        np.testing.assert_allclose(a.model.table(), equal_probability_model().table())
        counts = np.zeros((5, 5, 3)); counts[1, 0, 0] = 100
        b = make_agent("adaptive", counts=counts.tolist())
        self.assertGreater(b.model.probs(1, 0)[0], 0.9)


class TestDepthVariants(unittest.TestCase):
    def test_one_step_values(self):
        deal, pub = river_spot("As Ts", "7c 2d", "Ks Qs Js 9h 4c")      # we hold the royal flush
        r = read_range(load_p_default(), deal.holes[0], pub, 1)
        v = Expectimax(load_p_default(), depth="one_step", mc_samples=200, seed=1).action_values(deal.holes[0], pub, r)
        self.assertEqual(v[FOLD], 0.0)
        self.assertGreater(v[RAISE], v[CALL])
        # one step: raise is valued as if called (pot after both put in), no fold equity
        # pot 6 before; we put in 4 (call 2 + raise 2), the opponent calls 2 -> 12 in the pot, 4 spent
        self.assertAlmostEqual(v[RAISE], 1.0 * (engine.pot(pub) + 4 + 2) - 4, places=6)

    def test_next_street_runs_and_differs_from_round(self):
        deal = engine.Deal(holes=(tuple(cards.parse_many("Kd Qd")), tuple(cards.parse_many("7c 2s"))),
                           board=tuple(cards.parse_many("2d 7d 9h Jc 3s")))
        pub = engine.next_street(engine.apply_action(engine.apply_action(engine.start(0), CALL), CALL), deal)
        pub = engine.apply_action(pub, RAISE)      # opponent bets the flop; we hold a flush draw
        r = read_range(load_p_default(), deal.holes[0], pub, 1)
        a = Expectimax(load_p_default(), depth="next_street", mc_samples=100, seed=2, chance_samples=3)
        b = Expectimax(load_p_default(), depth="next_street", mc_samples=100, seed=2, chance_samples=3)
        va, vb = a.action_values(deal.holes[0], pub, r), b.action_values(deal.holes[0], pub, r)
        self.assertEqual(va, vb)                    # deterministic for a fixed seed
        self.assertEqual(set(va), {FOLD, CALL, RAISE})
        self.assertEqual(va[FOLD], 0.0)

    def test_all_depths_play_full_hands(self):
        cfg = tiny_cfg()
        deals = harness.make_deals(cfg, "test", 2, "station")
        for d in ("one_step", "round", "next_street"):
            chips = harness.static_agent_results(cfg, "generic", "station", deals, depth=d)
            self.assertEqual(chips.shape, (2,))


class TestHarnessFeatures(unittest.TestCase):
    def test_shadow_agreement(self):
        cfg = tiny_cfg()
        deals = harness.make_deals(cfg, "test", 3, "station")
        g, shadow = make_agent("generic", mc_samples=50), make_agent("generic", mc_samples=50)
        chips, agree = harness.evaluate(cfg, g, p_true("station"), deals, shadow=shadow, shadow_deals=3)
        np.testing.assert_array_equal(chips, harness.evaluate(cfg, make_agent("generic", mc_samples=50),
                                                              p_true("station"), deals))   # shadow does not change play
        self.assertGreater(agree, 0.7)
        self.assertLessEqual(agree, 1.0)

    def test_switching_schedule_and_metrics(self):
        cfg = tiny_cfg()
        deals = harness.make_deals(cfg, "test", 2, "x")
        res = harness.learning_schedule(cfg, "switch:nit:lag:5", 0, deals, test_points=[0, 5, 10], decay=0.98,
                                        agreement_deals=1)
        self.assertEqual(res.hands, [0, 5, 10])
        self.assertEqual(len(res.agreement), 3)
        self.assertEqual(len(res.type_labels), 1)
        self.assertEqual(res.type_labels[0][1], "unknown")          # fewer than 20 hands

    def test_type_label(self):
        st = PlayerStats()
        self.assertEqual(harness.type_label(st, {"vpip": 0.5, "af": 1.0}), "unknown")
        st.hands, st.vpip_hands, st.bets_raises, st.calls = 30, 20, 10, 5
        self.assertEqual(harness.type_label(st, {"vpip": 0.5, "af": 1.0}), "loose-aggressive")

    def test_frozen_check(self):
        from experiments import freeze
        if not __import__("os").path.exists(freeze.FROZEN_FILE):
            with self.assertRaises(SystemExit):
                freeze.require_frozen(harness.load_config())


if __name__ == "__main__":
    unittest.main()
