"""Card encoding and helpers.

A card is an int 0..51:  rank = c >> 2  (0 = '2' ... 12 = 'A'),  suit = c & 3.
Suits are 0..3 = s, h, d, c. Ints keep everything vectorizable with numpy.
"""

import numpy as np

RANK_CHARS = "23456789TJQKA"
SUIT_CHARS = "shdc"
SUIT_SYMBOLS = "♠♥♦♣"


def make_card(rank: int, suit: int) -> int:
    return (rank << 2) | suit


def rank_of(card):
    return card >> 2


def suit_of(card):
    return card & 3


def parse(text: str) -> int:
    """'As' -> card int. Rank char then suit char (case-insensitive)."""
    text = text.strip()
    if len(text) != 2:
        raise ValueError(f"bad card: {text!r}")
    rank = RANK_CHARS.find(text[0].upper())
    suit = SUIT_CHARS.find(text[1].lower())
    if rank < 0 or suit < 0:
        raise ValueError(f"bad card: {text!r}")
    return make_card(rank, suit)


def parse_many(text: str):
    """'As Kd 9c' -> [card, ...]"""
    return [parse(t) for t in text.split()]


def to_str(card: int, symbols: bool = False) -> str:
    suit = SUIT_SYMBOLS[card & 3] if symbols else SUIT_CHARS[card & 3]
    return RANK_CHARS[card >> 2] + suit


def cards_str(cards, symbols: bool = False) -> str:
    return " ".join(to_str(int(c), symbols) for c in cards)


# All 1326 hole-card pairs (c1 < c2) and a lookup from a pair to its index.
COMBOS = np.array([(a, b) for a in range(52) for b in range(a + 1, 52)], dtype=np.int64)
NUM_COMBOS = len(COMBOS)  # 1326

_COMBO_INDEX = np.full((52, 52), -1, dtype=np.int64)
for _i, (_a, _b) in enumerate(COMBOS):
    _COMBO_INDEX[_a, _b] = _i
    _COMBO_INDEX[_b, _a] = _i


def combo_index(c1, c2):
    """Index (0..1325) of the hole-card pair {c1, c2}; works on arrays too."""
    return _COMBO_INDEX[c1, c2]


def blocked_mask(cards) -> np.ndarray:
    """bool[1326]: True for combos that contain any of the given cards."""
    cards = np.asarray(list(cards), dtype=np.int64)
    if cards.size == 0:
        return np.zeros(NUM_COMBOS, dtype=bool)
    return np.isin(COMBOS, cards).any(axis=1)


def remaining_cards(excluded) -> np.ndarray:
    """All cards (sorted) not in `excluded`."""
    keep = np.ones(52, dtype=bool)
    keep[np.asarray(list(excluded), dtype=np.int64)] = False
    return np.nonzero(keep)[0]


def shuffled_deck(rng: np.random.Generator) -> np.ndarray:
    return rng.permutation(52)
