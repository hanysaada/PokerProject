import unittest

import numpy as np

from pokerai import cards


class TestCards(unittest.TestCase):
    def test_parse_roundtrip_all_cards(self):
        for c in range(52):
            self.assertEqual(cards.parse(cards.to_str(c)), c)

    def test_parse_values(self):
        self.assertEqual(cards.parse("2s"), 0)
        self.assertEqual(cards.parse("Ac"), 51)
        self.assertEqual(cards.rank_of(cards.parse("Td")), 8)
        self.assertEqual(cards.suit_of(cards.parse("Td")), 2)

    def test_parse_rejects_garbage(self):
        for bad in ("", "A", "1s", "Ax", "Asd"):
            with self.assertRaises(ValueError):
                cards.parse(bad)

    def test_combos(self):
        self.assertEqual(cards.NUM_COMBOS, 1326)
        self.assertEqual(len({tuple(r) for r in cards.COMBOS}), 1326)
        a, b = cards.parse("As"), cards.parse("Kd")
        self.assertEqual(cards.combo_index(a, b), cards.combo_index(b, a))
        i = cards.combo_index(a, b)
        self.assertEqual(set(cards.COMBOS[i]), {a, b})

    def test_blocked_mask(self):
        a, b = cards.parse("As"), cards.parse("Kd")
        self.assertEqual(cards.blocked_mask([]).sum(), 0)
        self.assertEqual(cards.blocked_mask([a]).sum(), 51)
        self.assertEqual(cards.blocked_mask([a, b]).sum(), 101)

    def test_remaining_and_shuffle(self):
        rem = cards.remaining_cards([0, 1, 2])
        self.assertEqual(len(rem), 49)
        self.assertNotIn(1, rem)
        deck = cards.shuffled_deck(np.random.default_rng(1))
        self.assertEqual(sorted(deck), list(range(52)))


if __name__ == "__main__":
    unittest.main()
