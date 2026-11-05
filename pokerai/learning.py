"""Learning P_learned from observed hands (V3 section 11).

Every opponent decision is one observation in the (situation, bucket, action) cell of its own
situation. The opponent's bucket at each decision uses the board visible at that decision.

  HARD update (cards shown at showdown): the real bucket gets +1.
  SOFT update (cards hidden): the 1 is split over buckets by the probability of each bucket
      given everything the opponent did in the hand (the final weighted range, P_learned as it
      was BEFORE this hand), mapped with the buckets of the board at that decision.

All observations of a hand are computed first and only then added, so a hand never influences
its own update. mode="hard_only" ignores hands without showdown (lecturer's ablation; off by
default).
"""

import numpy as np

from .buckets import bucket, bucket_all
from .engine import BOARD_LEN
from .hand_range import Range


def hand_range_from_record(model, record) -> Range:
    """The opponent's range at the end of the hand, replaying its actions with `model`."""
    r = Range.uniform(list(record.my_hole))
    shown = 0
    for e in record.opp_events:
        n = BOARD_LEN[e.street]
        if n > shown:
            r = r.remove_cards(record.board[shown:n])
            shown = n
        r = r.observe(model, e.situation, e.cap, e.action, bucket_all(record.board[:n], model.num_buckets))
    if len(record.board) > shown:
        r = r.remove_cards(record.board[shown:])
    return r


def observations(model, record):
    """List of (situation, bucket_weights[num_buckets], action) for one hand."""
    nb = model.num_buckets
    obs = []
    if record.opp_hole is not None:
        for e in record.opp_events:
            k = bucket(record.opp_hole, record.board[:BOARD_LEN[e.street]], nb)
            obs.append((e.situation, np.eye(nb)[k], e.action))
        return obs
    if not record.opp_events:
        return obs
    final = hand_range_from_record(model, record)
    for e in record.opp_events:
        mass = final.bucket_mass(bucket_all(record.board[:BOARD_LEN[e.street]], nb), nb)
        obs.append((e.situation, mass / mass.sum(), e.action))
    return obs


def update(model, record, mode: str = "hard_and_soft", decay: float = None) -> int:
    """Add the observations of one learning hand to a LearnedModel. Returns how many.
    decay (V3 E8): fade all earlier counts by this factor once per hand, before adding the new ones."""
    obs = [] if (mode == "hard_only" and record.opp_hole is None) else observations(model, record)
    if decay is not None:
        model.fade(decay)
    if not obs:
        return 0
    for situation, weights, action in obs:
        model.add(situation, weights, action)
    return len(obs)
