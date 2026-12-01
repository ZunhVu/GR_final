"""Controllers: ports of TrainingDummy.cs and ScriptedCPU.cs, plus a random and a replay controller.

A controller only answers get_command(fighter) -> Command once per tick, like IFighterController in Unity.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, fields
from typing import Dict, List, Optional, Tuple

from .data import LOW
from .fighter import ACTIVE, STARTUP, Command, Fighter

# ----------------------------------------------------------------------------- TrainingDummy

DUMMY_IDLE, DUMMY_ATTACK, DUMMY_BLOCK = "idle", "attack", "block"


class TrainingDummy:
    """Block state (the defensive dummy): guards in place, crouching against lows, and after blocking an attack it
    attacks back (counter_chance; counter_follow_up_chance after blocking a follow-up, which is very unsafe on block).
    The counter starts as soon as blockstun ends: the fastest reaching attack (the low stab after blocking low), walking
    in for up to counter_window_ticks when out of reach, and the follow-up when the counter hits. Then it guards again.
    Same logic as TrainingDummy.cs (Python's RNG instead of System.Random)."""

    def __init__(self, state: str = DUMMY_IDLE, seed: int = 1, counter_chance: float = 0.5,
                 counter_follow_up_chance: float = 1.0, counter_window_ticks: int = 12):
        self.state = state
        self.rng = random.Random(seed)
        self.counter_chance = counter_chance
        self.counter_follow_up_chance = counter_follow_up_chance
        self.counter_window_ticks = counter_window_ticks
        self.reset()

    def reset(self) -> None:
        self.blocked = False              # in blockstun from a blocked attack, waiting to counter
        self.blocked_follow_up = False
        self.blocked_low = False
        self.counter_ticks = 0            # > 0: counter-attacking
        self.counter_serial = -1          # attack serial when the counter started (one counter attack)

    def get_command(self, me: Fighter) -> Command:
        if self.state == DUMMY_ATTACK:
            n = len(me.data.attacks)
            return Command(attack=self.rng.randrange(n) if n > 0 else 0, follow_up=True)
        if self.state == DUMMY_BLOCK:
            return self._block(me)
        return Command()

    def _block(self, me: Fighter) -> Command:
        opp = me.opponent
        if opp is None:
            return Command(guard=True)
        if me.is_blockstun:
            if not self.blocked:
                self.blocked = True
                self.blocked_follow_up = False
                self.blocked_low = False
            self.blocked_follow_up |= opp.is_follow_up
            self.blocked_low |= opp.current_attack is not None and opp.current_attack.height == LOW
            self.counter_ticks = 0
        elif self.blocked and me.can_act:
            self.blocked = False
            chance = self.counter_follow_up_chance if self.blocked_follow_up else self.counter_chance
            if self.rng.random() < chance:
                self.counter_ticks = self.counter_window_ticks
                self.counter_serial = me.attack_serial
        if me.is_hitstun or me.is_knocked_down:
            self.counter_ticks = 0

        if self.counter_ticks > 0:
            cmd = Command()
            if me.attack_serial != self.counter_serial:    # the counter attack came out (no second one)
                if me.follow_up_available and not me.follow_up_after_block_open:
                    cmd.follow_up = True                   # it hit: finish with the follow-up
                    return cmd
                if me.is_attacking:
                    return cmd
                self.counter_ticks = 0                     # done: guard again
                low = opp.current_attack is not None and opp.current_attack.height == LOW
                return Command(guard=True, crouch=low)
            self.counter_ticks -= 1
            low = self.blocked_low
            if me.attack_would_reach(0, low):
                cmd.attack, cmd.crouch = 0, low
            elif me.attack_would_reach(0, not low):
                cmd.attack, cmd.crouch = 0, not low
            else:                                          # out of reach: walk in
                cmd.move_x = 1.0 if opp.x >= me.x else -1.0
            return cmd

        low = opp.current_attack is not None and opp.current_attack.height == LOW
        return Command(guard=True, crouch=low)

    def describe(self) -> str:
        return f"dummy_{self.state}"


# ----------------------------------------------------------------------------- ScriptedCPU

@dataclass
class CPUPersonality:
    attack_chance: float = 0.6
    block_chance: float = 0.5
    back_off_chance: float = 0.3
    low_vs_standing_block_chance: float = 0.7
    follow_up_chance: float = 0.8
    follow_up_on_block_chance: float = 0.15
    reaction_ticks: int = 8

    def as_dict(self) -> Dict[str, float]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


# Ranges used by RandomizePersonality (ScriptedCPU inspector defaults)
PERSONALITY_RANGES: Dict[str, Tuple[float, float]] = {
    "attack_chance": (0.1, 0.9),
    "block_chance": (0.0, 0.9),
    "back_off_chance": (0.0, 0.6),
    "low_vs_standing_block_chance": (0.0, 1.0),
    "follow_up_chance": (0.3, 1.0),
    "follow_up_on_block_chance": (0.0, 0.6),
    "reaction_ticks": (4, 16),
}


class ScriptedCPU:
    """Rule-based opponent. Same decision logic as ScriptedCPU.cs (Python's RNG instead of System.Random)."""

    def __init__(self, personality: Optional[CPUPersonality] = None, seed: int = 1,
                 randomize_each_round: bool = False, extreme_chance: float = 0.2,
                 threat_range: float = 0.5, remember_block_ticks: int = 60, follow_up_delay_ticks: int = 2):
        self.base = personality or CPUPersonality()
        self.p = CPUPersonality(**self.base.as_dict())
        self.seed = seed
        self.rng = random.Random(seed)
        self.personality_rng = random.Random(seed * 7919 + 1)
        self.randomize_each_round = randomize_each_round
        self.extreme_chance = extreme_chance
        self.threat_range = threat_range
        self.remember_block_ticks = remember_block_ticks
        self.follow_up_delay_ticks = follow_up_delay_ticks
        self._clear()

    def _clear(self) -> None:
        self.ticks_until_decision = 0
        self.move_sign = 0
        self.pending_attack = -1
        self.crouch_plan = False
        self.standing_block_memory = 0
        self.follow_up_wait = -1
        self.follow_up_go = False

    def reset(self) -> None:
        """Round start (MatchSetup.OnRoundStarted): a new style if randomizing."""
        if self.randomize_each_round:
            self.randomize_personality()

    def randomize_personality(self) -> None:
        for name, (lo, hi) in PERSONALITY_RANGES.items():
            r = self.personality_rng.random()
            if self.personality_rng.random() < self.extreme_chance:
                r = 0.0 if r < 0.5 else 1.0
            v = lo + (hi - lo) * r
            setattr(self.p, name, int(round(v)) if name == "reaction_ticks" else v)
        self.ticks_until_decision = 0
        self.standing_block_memory = 0
        self.follow_up_wait = -1

    def describe(self) -> str:
        p = self.p
        return (f"cpu(attack {p.attack_chance:.2f}, block {p.block_chance:.2f}, back off {p.back_off_chance:.2f}, "
                f"low {p.low_vs_standing_block_chance:.2f}, fu {p.follow_up_chance:.2f}/{p.follow_up_on_block_chance:.2f}, "
                f"reaction {p.reaction_ticks})")

    def _roll(self, chance: float) -> bool:
        return self.rng.random() < chance

    def get_command(self, me: Fighter) -> Command:
        opp = me.opponent
        cmd = Command()
        if opp is None:
            return cmd
        if opp.is_blockstun and not opp.is_crouching:
            self.standing_block_memory = self.remember_block_ticks
        elif opp.is_hitstun or opp.is_crouching:
            self.standing_block_memory = 0
        elif self.standing_block_memory > 0:
            self.standing_block_memory -= 1

        dx = opp.x - me.x
        toward = 1.0 if dx >= 0.0 else -1.0
        self.ticks_until_decision -= 1
        if self.ticks_until_decision <= 0:
            self.ticks_until_decision = self.p.reaction_ticks
            self._decide(me, abs(dx))

        cmd.move_x = self.move_sign * toward
        cmd.crouch = self.crouch_plan
        if self.pending_attack >= 0:
            cmd.attack = self.pending_attack
            self.pending_attack = -1

        if me.follow_up_available:
            if self.follow_up_wait < 0:
                self.follow_up_wait = self.follow_up_delay_ticks
                self.follow_up_go = self._roll(self.p.follow_up_on_block_chance if me.follow_up_after_block_open
                                               else self.p.follow_up_chance)
            if self.follow_up_go:
                go = self.follow_up_wait <= 0
                self.follow_up_wait -= 1
                if go:
                    cmd.follow_up = True
        else:
            self.follow_up_wait = -1
        return cmd

    def _decide(self, me: Fighter, dist: float) -> None:
        self.move_sign = 1
        self.pending_attack = -1
        self.crouch_plan = False
        if self._is_threatened(me, dist) and self._roll(self.p.block_chance):
            self.move_sign = -1
            self.crouch_plan = self._threat_is_low(me)
            return
        ok, attack, crouching = self._pick_reachable_attack(me)
        if ok:
            if self._roll(self.p.attack_chance):
                self.move_sign = 0
                self.pending_attack = attack
                self.crouch_plan = crouching
            else:
                self.move_sign = -1 if self._roll(self.p.back_off_chance) else 0

    def _pick_reachable_attack(self, me: Fighter) -> Tuple[bool, int, bool]:
        prefer_low = self.standing_block_memory > 0 and self._roll(self.p.low_vs_standing_block_chance)
        if prefer_low:
            ok, attack = self._pick_from(me, True)
            if ok:
                return True, attack, True
        stand = len(me.data.attacks)
        total = stand + len(me.data.crouch_attacks)
        if total == 0:
            return False, -1, False
        start = self.rng.randrange(total)
        for k in range(total):
            i = (start + k) % total
            low = i >= stand
            index = i - stand if low else i
            if me.attack_would_reach(index, low):
                return True, index, low
        return False, -1, False

    def _pick_from(self, me: Fighter, crouch_list: bool) -> Tuple[bool, int]:
        count = len(me.data.crouch_attacks if crouch_list else me.data.attacks)
        if count == 0:
            return False, -1
        start = self.rng.randrange(count)
        for k in range(count):
            i = (start + k) % count
            if me.attack_would_reach(i, crouch_list):
                return True, i
        return False, -1

    def _is_threatened(self, me: Fighter, dist: float) -> bool:
        phase = me.opponent.attack_phase
        return dist < self.threat_range and phase in (STARTUP, ACTIVE)

    @staticmethod
    def _threat_is_low(me: Fighter) -> bool:
        a = me.opponent.current_attack
        return a is not None and a.height == LOW


# ----------------------------------------------------------------------------- others

class RandomController:
    """Random buttons, held for a few ticks. A weak sanity baseline."""

    def __init__(self, seed: int = 0, hold_ticks: int = 4):
        self.rng = random.Random(seed)
        self.hold_ticks = hold_ticks
        self.left = 0
        self.cmd = Command()

    def reset(self) -> None:
        self.left = 0

    def get_command(self, me: Fighter) -> Command:
        if self.left <= 0:
            self.left = self.hold_ticks
            toward = 1.0 if me.opponent is not None and me.opponent.x >= me.x else -1.0
            self.cmd = Command(move_x=self.rng.choice((-1.0, 0.0, 1.0)) * toward,
                               attack=0 if self.rng.random() < 0.3 else -1,
                               crouch=self.rng.random() < 0.3,
                               follow_up=self.rng.random() < 0.5)
        self.left -= 1
        c = self.cmd
        self.cmd = Command(c.move_x, -1, c.crouch, c.guard, c.follow_up)   # one press per hold
        return c

    def describe(self) -> str:
        return "random"


class ReplayController:
    """Feeds back the commands recorded by MatchRecorder (inputFormat 'tick,player,moveX,attack,crouch,guard,followUp')."""

    def __init__(self, inputs: List[str], player: int, clock):
        self.changes: Dict[int, Command] = {}
        for line in inputs:
            t, p, mx, atk, cr, gd, fu = line.split(",")
            if int(p) == player:
                self.changes[int(t)] = Command(float(mx), int(atk), cr == "1", gd == "1", fu == "1")
        self.clock = clock          # callable returning the current match tick
        self.current = Command()

    def get_command(self, me: Fighter) -> Command:
        c = self.changes.get(self.clock())
        if c is not None:
            self.current = c
        return self.current
