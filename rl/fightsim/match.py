"""Python port of RoundManager.cs: the referee, the clock and the tick order.

A tick (RoundManager.FixedUpdate):
  ReadCommand -> Advance -> CollectHits -> apply hits (only while Fighting) -> Move -> SeparateBodies -> CommitMove,
  then the phase logic (intro countdown, round clock, KO / time-out check, pauses, next round / match).
"""
from __future__ import annotations

from typing import Callable, List, Optional

from .data import DEFAULT_STAGE, TICKS_PER_SECOND, CharacterData, Stage, default_character
from .fighter import HIT_NONE, Fighter, PendingHit, separate_bodies

INTRO, FIGHTING, ROUND_OVER, MATCH_OVER = 0, 1, 2, 3


def seconds_to_ticks(seconds: float) -> int:
    return int(round(seconds * TICKS_PER_SECOND))


class Match:
    def __init__(self, p1: Fighter, p2: Fighter, round_seconds: float = 100.0, rounds_to_win: int = 2,
                 intro_ticks: int = 60, round_over_ticks: int = 90, match_over_ticks: int = 180,
                 auto_restart_match: bool = False):
        self.fighters: List[Fighter] = [p1, p2]
        p1.opponent, p2.opponent = p2, p1
        self.round_seconds = round_seconds
        self.rounds_to_win = rounds_to_win
        self.intro_ticks = intro_ticks
        self.round_over_ticks = max(1, round_over_ticks)
        self.match_over_ticks = max(1, match_over_ticks)
        self.auto_restart_match = auto_restart_match

        self.phase = FIGHTING
        self.phase_ticks_left = 0
        self.timer_ticks_left = 0
        self.wins = [0, 0]
        self.round_number = 1
        self.match_tick = 0
        self.last_round_winner = -1
        self.last_round_reason = ""
        self.match_winner = -2
        self._hits: List[PendingHit] = []

        # events (lists of callbacks), like the C# events
        self.hit_applied: List[Callable[[PendingHit, int, int], None]] = []   # hit, type, damage
        self.round_ended: List[Callable[[int], None]] = []                    # winner 0 / 1 / -1 draw
        self.match_ended: List[Callable[[int], None]] = []
        self.round_started: List[Callable[[int], None]] = []
        self.match_started: List[Callable[[], None]] = []

    # ------------------------------------------------------------------ configuration
    @classmethod
    def create(cls, character: Optional[CharacterData] = None, stage: Stage = DEFAULT_STAGE, **kwargs) -> "Match":
        character = character or default_character()
        p1 = Fighter(character, stage, "P1")
        p2 = Fighter(character, stage, "P2")
        p1.set_start(stage.p1_spawn[0], stage.p1_spawn[1], True)
        p2.set_start(stage.p2_spawn[0], stage.p2_spawn[1], False)
        return cls(p1, p2, **kwargs)

    def configure_for_agent_training(self) -> None:
        """RoundManager.ConfigureForAgentTraining: no pauses, auto restart."""
        self.intro_ticks = 0
        self.round_over_ticks = 1
        self.match_over_ticks = 1
        self.auto_restart_match = True

    @property
    def round_ticks(self) -> int:
        return seconds_to_ticks(self.round_seconds)

    # ------------------------------------------------------------------ match / round flow
    def start_match(self) -> None:
        self.match_winner = -2
        self.wins = [0, 0]
        self.round_number = 1
        self.match_tick = 0
        for cb in self.match_started:
            cb()
        self.start_round()

    def start_round(self) -> None:
        for f in self.fighters:
            f.reset_fighter()
        self.timer_ticks_left = self.round_ticks
        self.last_round_winner = -1
        self.last_round_reason = ""
        for cb in self.round_started:
            cb(self.round_number)
        if self.intro_ticks > 0:
            self.phase = INTRO
            self.phase_ticks_left = self.intro_ticks
            self._lock_input(True)
        else:
            self._begin_fighting()

    def _begin_fighting(self) -> None:
        self.phase = FIGHTING
        self._lock_input(False)

    def _lock_input(self, locked: bool) -> None:
        for f in self.fighters:
            f.input_locked = locked

    # ------------------------------------------------------------------ one tick
    def step(self) -> None:
        """RoundManager.FixedUpdate."""
        self.step_fighters()
        tick_done = self.match_tick
        if self.phase == INTRO:
            self.phase_ticks_left -= 1
            if self.phase_ticks_left <= 0:
                self._begin_fighting()
        elif self.phase == FIGHTING:
            if self.timer_ticks_left > 0:
                self.timer_ticks_left -= 1
            self._check_round_end()
        elif self.phase == ROUND_OVER:
            self.phase_ticks_left -= 1
            if self.phase_ticks_left <= 0:
                if self._match_winner() != -2:
                    self._end_match()
                else:
                    self.round_number += 1
                    self.start_round()
        elif self.phase == MATCH_OVER:
            if self.phase_ticks_left > 0:
                self.phase_ticks_left -= 1
            if self.phase_ticks_left <= 0 and self.auto_restart_match:
                self.start_match()
        if self.match_tick == tick_done:
            self.match_tick += 1

    def step_fighters(self) -> None:
        a, b = self.fighters
        a.read_command()
        b.read_command()
        a.advance()
        b.advance()
        hits = self._hits
        hits.clear()
        a.collect_hits(hits)
        b.collect_hits(hits)
        if self.phase == FIGHTING:
            for h in hits:
                before = h.target.health.current
                hit_type = h.target.receive_hit(h.attack, h.attacker_x, h.attacker)
                damage = before - h.target.health.current
                if hit_type != HIT_NONE:
                    for cb in self.hit_applied:
                        cb(h, hit_type, damage)
        a.move()
        b.move()
        separate_bodies(a, b)
        a.commit_move()
        b.commit_move()

    # ------------------------------------------------------------------ round end
    def _check_round_end(self) -> None:
        p1, p2 = self.fighters
        p1_ko, p2_ko = p1.is_ko, p2.is_ko
        if p1_ko or p2_ko:
            winner = -1 if (p1_ko and p2_ko) else (1 if p1_ko else 0)
            self._end_round(winner, "DOUBLE K.O." if winner == -1 else "K.O.")
        elif self.timer_ticks_left <= 0:
            h1 = p1.health.current / p1.health.max
            h2 = p2.health.current / p2.health.max
            winner = -1 if abs(h1 - h2) < 1e-6 else (0 if h1 > h2 else 1)
            self._end_round(winner, "TIME")

    def _end_round(self, winner: int, reason: str) -> None:
        if winner == -1:
            self.wins[0] += 1
            self.wins[1] += 1
        else:
            self.wins[winner] += 1
        self.last_round_winner = winner
        self.last_round_reason = reason
        self.phase = ROUND_OVER
        self.phase_ticks_left = self.round_over_ticks
        self._lock_input(True)
        for cb in self.round_ended:
            cb(winner)

    def _match_winner(self) -> int:
        p1_won = self.wins[0] >= self.rounds_to_win
        p2_won = self.wins[1] >= self.rounds_to_win
        if p1_won and p2_won:
            return -1
        if p1_won:
            return 0
        if p2_won:
            return 1
        return -2

    def _end_match(self) -> None:
        self.match_winner = self._match_winner()
        self.phase = MATCH_OVER
        self.phase_ticks_left = self.match_over_ticks
        for cb in self.match_ended:
            cb(self.match_winner)

    # Used by the gym env, which starts the next round itself instead of waiting for the pause
    @property
    def match_decided(self) -> bool:
        return self._match_winner() != -2
