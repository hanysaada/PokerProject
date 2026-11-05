"""Heads-up limit Hold'em rules as pure functions.

Game (fixed, see PROJECT_PLAN.md): small blind 1, big blind 2, one fixed raise unit of 2,
at most MAX_RAISES raises per betting round (a bet is the first raise), stacks never run
out (no all-in). The button posts the small blind and acts first pre-flop; the other
player acts first on later streets.

`Public` holds everything both players can see. Hole cards live in `Deal`, and a player
only ever receives a `PlayerView` (own hole cards + public state), so an agent cannot read
the opponent's cards. `apply_action` leaves a closed round at `round_over=True` without
revealing cards, which lets the search stop at the end of a betting round.
"""

from dataclasses import dataclass, replace
from typing import Tuple

import numpy as np

from .cards import shuffled_deck
from .evaluator import showdown

SB = 1
BB = 2
RAISE_UNIT = 2
MAX_RAISES = 4

FOLD, CALL, RAISE = 0, 1, 2          # CALL = check when nothing is owed, RAISE = bet then
ACTION_NAMES = {FOLD: "fold", CALL: "call", RAISE: "raise"}

BOARD_LEN = (0, 3, 4, 5)             # visible board cards per street
STREET_NAMES = ("preflop", "flop", "turn", "river")
NUM_SITUATIONS = 5                   # see situation()


@dataclass(frozen=True)
class Event:
    player: int
    street: int
    action: int
    situation: int
    cap: bool                         # raise limit was reached when this player acted


@dataclass(frozen=True)
class Public:
    button: int
    street: int
    board: Tuple[int, ...]            # visible board cards
    contrib: Tuple[int, int]          # total chips each player has put in this hand
    to_act: int
    raises: int                       # raises (a bet counts) so far this round
    acted: Tuple[bool, bool]          # has each player acted this round
    folded: int                       # -1 or the player who folded
    round_over: bool
    history: Tuple[Event, ...]


@dataclass(frozen=True)
class Deal:
    holes: Tuple[Tuple[int, int], Tuple[int, int]]
    board: Tuple[int, ...]            # all five board cards


@dataclass(frozen=True)
class PlayerView:
    player: int
    hole: Tuple[int, int]
    pub: Public


def make_deal(rng: np.random.Generator) -> Deal:
    d = [int(c) for c in shuffled_deck(rng)[:9]]
    return Deal(holes=((d[0], d[1]), (d[2], d[3])), board=tuple(d[4:9]))


def start(button: int) -> Public:
    contrib = [0, 0]
    contrib[button] = SB
    contrib[1 - button] = BB
    # The big blind counts as the first bet of the pre-flop round (V3 section 1).
    return Public(button=button, street=0, board=(), contrib=tuple(contrib), to_act=button,
                  raises=1, acted=(False, False), folded=-1, round_over=False, history=())


def to_call(pub: Public) -> int:
    return pub.contrib[1 - pub.to_act] - pub.contrib[pub.to_act]


def is_terminal(pub: Public) -> bool:
    return pub.folded >= 0 or (pub.round_over and pub.street == 3)


def legal_actions(pub: Public) -> Tuple[int, ...]:
    if is_terminal(pub) or pub.round_over:
        return ()
    if to_call(pub) == 0:
        return (CALL, RAISE)
    if pub.raises < MAX_RAISES:
        return (FOLD, CALL, RAISE)
    return (FOLD, CALL)


def situation(pub: Public) -> int:
    """Model key for the player to act: 0 = nobody has bet, else 1 + 2*earlier_raise + river."""
    if to_call(pub) == 0:
        return 0
    earlier_raise = 1 if pub.raises >= 2 else 0
    river = 1 if pub.street == 3 else 0
    return 1 + 2 * earlier_raise + river


def cap_reached(pub: Public) -> bool:
    """True when the player to act faces a bet and cannot raise any more."""
    return to_call(pub) > 0 and pub.raises >= MAX_RAISES


def apply_action(pub: Public, action: int) -> Public:
    if action not in legal_actions(pub):
        raise ValueError(f"illegal action {action} in {pub}")
    me, opp = pub.to_act, 1 - pub.to_act
    event = Event(me, pub.street, action, situation(pub), cap_reached(pub))
    history = pub.history + (event,)
    contrib = list(pub.contrib)
    acted = list(pub.acted)
    if action == FOLD:
        return replace(pub, folded=me, history=history)
    if action == CALL:
        contrib[me] = contrib[opp]
        round_over = pub.acted[opp]
        acted[me] = True
        return replace(pub, contrib=tuple(contrib), acted=tuple(acted), to_act=opp,
                       round_over=round_over, history=history)
    contrib[me] = contrib[opp] + RAISE_UNIT
    acted[me] = True
    return replace(pub, contrib=tuple(contrib), acted=tuple(acted), to_act=opp,
                   raises=pub.raises + 1, history=history)


def next_street(pub: Public, deal: Deal) -> Public:
    """Reveal the next board cards after a closed round (not on the river)."""
    if not pub.round_over or pub.folded >= 0 or pub.street >= 3:
        raise ValueError("round is not over")
    street = pub.street + 1
    return replace(pub, street=street, board=deal.board[:BOARD_LEN[street]], to_act=1 - pub.button,
                   raises=0, acted=(False, False), round_over=False)


def payoff(pub: Public, deal: Deal) -> Tuple[int, int]:
    """Chips won/lost by each player over the hand (zero-sum)."""
    if not is_terminal(pub):
        raise ValueError("hand is not over")
    if pub.folded >= 0:
        loser = pub.folded
        amt = pub.contrib[loser]
        return (-amt, amt) if loser == 0 else (amt, -amt)
    result = int(showdown(deal.holes[0], deal.holes[1], deal.board))
    if result == 0:
        return (0, 0)
    winner = 0 if result > 0 else 1
    amt = pub.contrib[1 - winner]
    return (amt, -amt) if winner == 0 else (-amt, amt)


def view(pub: Public, deal: Deal, player: int) -> PlayerView:
    return PlayerView(player=player, hole=deal.holes[player], pub=pub)


def pot(pub: Public) -> int:
    return pub.contrib[0] + pub.contrib[1]
