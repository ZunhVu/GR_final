"""Python port of OpponentProfile.cs: the opponent's habits as 7 moving-average rates (the agent's short-term memory)."""
from __future__ import annotations

from typing import List

from .fighter import BLOCKED, Fighter

COUNT = 7
RATE = 0.15
OPPORTUNITY_TICKS = 8
AFTER_BLOCKSTUN_TICKS = 10
ATTACK_DISTANCE = 0.5


def _mix(old: float, happened: bool) -> float:
    return old + RATE * ((1.0 if happened else 0.0) - old)


class OpponentProfile:
    def __init__(self) -> None:
        self.reset(None)

    def reset(self, opponent: Fighter | None) -> None:
        self.block_rate = self.crouch_block_share = self.attack_rate = self.low_share = 0.5
        self.follow_up_after_block = self.attack_after_blockstun = self.whiff_rate = 0.5
        self.opponent_was_free = False
        self.last_serial = opponent.attack_serial if opponent is not None else 0
        self.was_attacking = self.attack_connected = self.was_blockstun = False
        self.after_blockstun_left = -1
        self.opportunity_left = -1
        self.watching_follow_up = False
        self.attacked_in_opportunity = False

    def values(self, enabled: bool = True) -> List[float]:
        if not enabled:
            return [0.0] * COUNT
        return [self.block_rate, self.crouch_block_share, self.attack_rate, self.low_share,
                self.follow_up_after_block, self.attack_after_blockstun, self.whiff_rate]

    def tick(self, me: Fighter, opp: Fighter) -> None:
        attack_started = opp.attack_serial != self.last_serial
        self.last_serial = opp.attack_serial

        if attack_started and not opp.is_follow_up:
            self.low_share = _mix(self.low_share, opp.is_crouching)

        ended = self.was_attacking and (not opp.is_attacking or attack_started)
        if ended and not self.attack_connected:
            self.whiff_rate = _mix(self.whiff_rate, True)
        elif ended:
            self.whiff_rate = _mix(self.whiff_rate, False)
        if attack_started or not opp.is_attacking:
            self.attack_connected = False
        self.was_attacking = opp.is_attacking

        distance = abs(opp.x - me.x)
        free = opp.can_act and not opp.is_attacking
        if self.opportunity_left < 0 and free and distance < ATTACK_DISTANCE:
            self.opportunity_left = OPPORTUNITY_TICKS
            self.attacked_in_opportunity = False
        if self.opportunity_left >= 0:
            if attack_started:
                self.attacked_in_opportunity = True
            self.opportunity_left -= 1
            if self.opportunity_left < 0:
                self.attack_rate = _mix(self.attack_rate, self.attacked_in_opportunity)

        if self.was_blockstun and not opp.is_blockstun:
            self.after_blockstun_left = AFTER_BLOCKSTUN_TICKS
        self.was_blockstun = opp.is_blockstun
        if self.after_blockstun_left >= 0:
            if attack_started:
                self.attack_after_blockstun = _mix(self.attack_after_blockstun, True)
                self.after_blockstun_left = -1
            else:
                self.after_blockstun_left -= 1
                if self.after_blockstun_left < 0:
                    self.attack_after_blockstun = _mix(self.attack_after_blockstun, False)

        if opp.follow_up_after_block_open:
            self.watching_follow_up = True
        elif self.watching_follow_up:
            self.follow_up_after_block = _mix(self.follow_up_after_block, opp.is_follow_up)
            self.watching_follow_up = False

        self.opponent_was_free = free

    def on_we_hit_them(self, hit_type: int, opp: Fighter) -> None:
        if not self.opponent_was_free:
            return
        blocked = hit_type == BLOCKED
        self.block_rate = _mix(self.block_rate, blocked)
        if blocked:
            self.crouch_block_share = _mix(self.crouch_block_share, opp.is_crouching)

    def on_they_hit_us(self) -> None:
        self.attack_connected = True
