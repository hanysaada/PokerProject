"""Summary numbers about a player (V3 section 5.1). Used only for labels and sanity checks;
the agent's decisions never use them."""

from dataclasses import dataclass

from .engine import CALL, FOLD, RAISE


@dataclass
class PlayerStats:
    hands: int = 0
    vpip_hands: int = 0          # voluntarily put money in pre-flop (blinds and BB checks excluded)
    pfr_hands: int = 0           # raised pre-flop
    bets_raises: int = 0
    calls: int = 0               # calls of a bet (checks excluded)
    bets_faced: int = 0
    folds_to_bet: int = 0
    saw_flop: int = 0
    showdowns: int = 0

    def add(self, result, seat: int) -> None:
        self.hands += 1
        mine = [e for e in result.pub.history if e.player == seat]
        pre = [e for e in mine if e.street == 0]
        # pre-flop: a call counts as voluntary only if it was a call of a bet (situation > 0)
        if any(e.action == RAISE or (e.action == CALL and e.situation > 0) for e in pre):
            self.vpip_hands += 1
        if any(e.action == RAISE for e in pre):
            self.pfr_hands += 1
        for e in mine:
            facing = e.situation > 0
            if e.action == RAISE:
                self.bets_raises += 1
            elif e.action == CALL and facing:
                self.calls += 1
            if facing:
                self.bets_faced += 1
                self.folds_to_bet += e.action == FOLD
        if any(e.street >= 1 for e in result.pub.history):
            self.saw_flop += 1
            self.showdowns += result.showdown

    @property
    def vpip(self):
        return self.vpip_hands / max(self.hands, 1)

    @property
    def pfr(self):
        return self.pfr_hands / max(self.hands, 1)

    @property
    def af(self):
        return self.bets_raises / max(self.calls, 0.5)      # small correction when calls = 0

    @property
    def fold_to_bet(self):
        return self.folds_to_bet / max(self.bets_faced, 1)

    @property
    def wtsd(self):
        return self.showdowns / max(self.saw_flop, 1)
