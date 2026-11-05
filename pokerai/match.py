"""Playing hands: drives two agents through the engine and builds learning records.

An agent is any object with
    act(view: PlayerView) -> action
    end_hand(record: HandRecord) -> None        (optional learning hook)
The record handed to a player contains the OTHER player's decisions and, only if the
hand reached showdown, the other player's hole cards.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

from . import engine
from .engine import Deal, Event, Public


@dataclass(frozen=True)
class HandRecord:
    me: int
    my_hole: Tuple[int, int]
    board: Tuple[int, ...]                 # board visible at the end of the hand
    opp_events: Tuple[Event, ...]          # the opponent's decisions, in order
    opp_hole: Optional[Tuple[int, int]]    # only if the hand reached showdown


@dataclass(frozen=True)
class HandResult:
    payoffs: Tuple[int, int]
    pub: Public
    deal: Deal
    showdown: bool


def record_for(result: HandResult, player: int) -> HandRecord:
    other = 1 - player
    events = tuple(e for e in result.pub.history if e.player == other)
    return HandRecord(
        me=player,
        my_hole=result.deal.holes[player],
        board=result.pub.board,
        opp_events=events,
        opp_hole=result.deal.holes[other] if result.showdown else None,
    )


def play_hand(deal: Deal, button: int, agents, notify: bool = True) -> HandResult:
    """Play one hand; agents[i] sits in seat i. Calls end_hand on both agents if `notify`."""
    pub = engine.start(button)
    while not engine.is_terminal(pub):
        if pub.round_over:
            pub = engine.next_street(pub, deal)
            continue
        seat = pub.to_act
        action = agents[seat].act(engine.view(pub, deal, seat))
        pub = engine.apply_action(pub, action)
    showdown = pub.folded < 0
    result = HandResult(engine.payoff(pub, deal), pub, deal, showdown)
    if notify:
        for seat in (0, 1):
            hook = getattr(agents[seat], "end_hand", None)
            if hook is not None:
                hook(record_for(result, seat))
    return result
