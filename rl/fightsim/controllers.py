"""Controllers: ports of TrainingDummy.cs and ScriptedCPU.cs, plus a random and a replay controller.

A controller only answers get_command(fighter) -> Command once per tick, like IFighterController in Unity.
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, fields
from typing import Dict, List, Optional, Tuple

from .data import LOW
from .fighter import ACTIVE, RECOVERY, STARTUP, Command, Fighter, overlaps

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


# Ranges of the random CPU styles (cpu_random); Python only
PERSONALITY_RANGES: Dict[str, Tuple[float, float]] = {
    "attack_chance": (0.1, 0.9),
    "block_chance": (0.0, 0.9),
    "back_off_chance": (0.0, 0.6),
    "low_vs_standing_block_chance": (0.0, 1.0),
    "follow_up_chance": (0.3, 1.0),
    "follow_up_on_block_chance": (0.0, 0.6),
    "reaction_ticks": (4, 16),
}
# cpu_random_fast: the same random styles, but it decides (and reacts) every 2-6 ticks instead of 4-16
FAST_PERSONALITY_RANGES: Dict[str, Tuple[float, float]] = dict(PERSONALITY_RANGES, reaction_ticks=(2, 6))


class ScriptedCPU:
    """Rule-based opponent. Same decision logic as ScriptedCPU.cs (Python's RNG instead of System.Random)."""

    def __init__(self, personality: Optional[CPUPersonality] = None, seed: int = 1,
                 randomize_each_round: bool = False, extreme_chance: float = 0.2,
                 threat_range: float = 0.5, remember_block_ticks: int = 60, follow_up_delay_ticks: int = 2,
                 ranges: Optional[Dict[str, Tuple[float, float]]] = None):
        self.ranges = ranges or PERSONALITY_RANGES      # the random styles (randomize_each_round)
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
        """Round start: a new random style if randomizing (cpu_random)."""
        if self.randomize_each_round:
            self.randomize_personality()

    def randomize_personality(self) -> None:
        for name, (lo, hi) in self.ranges.items():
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


# ----------------------------------------------------------------------------- PunisherCPU

class _Seen:
    """What the punisher saw of its opponent on one tick (it acts on what it saw `reaction` ticks ago)."""
    __slots__ = ("attacking", "recovery", "low", "serial", "whiff", "follow_up", "crouching", "ticks_left")

    def __init__(self, me: Fighter, opp: Fighter):
        phase = opp.attack_phase
        atk = opp.current_attack
        self.attacking = phase in (STARTUP, ACTIVE)
        self.recovery = phase == RECOVERY
        self.low = atk is not None and atk.height == LOW
        self.serial = opp.attack_serial
        self.follow_up = opp.is_follow_up
        # the attack cannot reach from where it is (the stabs don't move forward): it will whiff
        self.whiff = self.attacking and atk is not None and not me.is_hit_by(opp.attack_hitbox(atk))
        self.crouching = opp.is_crouching
        self.ticks_left = opp.recovery_ticks_left    # ticks until the attack (with its recovery) is over


class PunisherCPU:
    """A reactive rule-based opponent for training (Python only, not in the Unity game).

    Unlike ScriptedCPU, which mostly rolls dice on a timer, it reads the opponent's state, with a human-like reaction
    delay (a new delay each round, `reaction_range` ticks), and punishes mistakes:
      - an attack that will whiff (started out of reach): it walks in and hits during the recovery (punish counter)
      - an attack that will reach: it blocks it (block_chance; crouching blocks both attacks), then punishes the
        recovery if it can still reach in time
      It only commits to a punish that the frame data says will land: from what it saw `reaction` ticks ago it knows
      how much of the attack is left now (seen ticks left - reaction), and it needs its startup (+ walking) to hit;
      otherwise it guards.
      - after blocking it takes its turn when the attack left the attacker in recovery long enough to be punished
        (the stab: +3 for the blocker); after an even one (the low stab) it attacks only with turn_chance
      - its hit opens the follow-up: it uses it (follow_up_chance; follow_up_on_block_chance after a block)
      - neutral, re-planned every `neutral_ticks`: in the opponent's reach it crouch-guards (guard_chance), pokes
        (poke_chance, the low stab against a standing opponent) or backs off; out of reach it waits at the edge or
        walks in (approach_chance), so waiting for the time-out is not free; it never pokes into an attack it sees
      - it adapts to how aggressive the opponent is (attacks seen in the last 2 s): against attack spam it guards
        more (up to max_guard_chance), pokes, approaches and takes turns less, so pressing buttons in reach or
        whiffing at range stops working (a time-out draw costs the agent -0.5)
    The delay (2-5 ticks) is faster than a person, about as fast as the agent (a decision every 4 ticks).
    A delay shorter than an attack's startup (low stab 5, stab 6 ticks) means it can block an attack it didn't
    expect; a guard it already holds blocks anything. The agent has to bait it (whiff into its pokes, attack after
    its blocked attacks) instead of pressing buttons in reach."""

    def __init__(self, seed: int = 1, reaction_range: Tuple[int, int] = (2, 5), block_chance: float = 0.9,
                 whiff_punish_chance: float = 0.9, turn_chance: float = 0.6, guard_chance: float = 0.5,
                 poke_chance: float = 0.3, approach_chance: float = 0.35, back_off_chance: float = 0.3,
                 low_share: float = 0.7, follow_up_chance: float = 0.9, follow_up_on_block_chance: float = 0.1,
                 neutral_ticks: int = 8, max_guard_chance: float = 0.9, aggression_window: int = 120,
                 aggressive_attacks: int = 3):
        self.rng = random.Random(seed)
        self.reaction_range = reaction_range
        self.block_chance = block_chance
        self.whiff_punish_chance = whiff_punish_chance
        self.turn_chance = turn_chance
        self.guard_chance = guard_chance
        self.poke_chance = poke_chance
        self.approach_chance = approach_chance
        self.back_off_chance = back_off_chance
        self.low_share = low_share
        self.follow_up_chance = follow_up_chance
        self.follow_up_on_block_chance = follow_up_on_block_chance
        self.neutral_ticks = neutral_ticks
        self.max_guard_chance = max_guard_chance
        self.aggression_window = aggression_window      # ticks
        self.aggressive_attacks = aggressive_attacks    # attacks in the window = fully aggressive
        self.reaction = reaction_range[0]
        self.reset()

    def reset(self) -> None:
        """Round start: a new reaction delay."""
        self.reaction = self.rng.randint(*self.reaction_range)
        self.seen: deque = deque(maxlen=self.reaction + 1)   # oldest first; [0] is `reaction` ticks old
        self.mode = "neutral"          # neutral / block / punish
        self.punish_left = 0           # punish: ticks the opponent's attack has left now (from frame data)
        self.block_low = False
        self.last_serial = -1          # the opponent attack it already reacted to
        self.neutral_left = 0
        self.neutral_plan = (0, False)  # (move: -1 back / 0 / +1 forward, guard)
        self.was_blockstun = False
        self.tick = 0
        self.attack_ticks: deque = deque()   # when it saw the opponent's attacks start
        self.fu_decided = False
        self.fu_go = False

    def describe(self) -> str:
        return f"cpu_punisher(reaction {self.reaction})"

    def _roll(self, chance: float) -> bool:
        return self.rng.random() < chance

    def aggression(self) -> float:
        """0 (no attacks in the last aggression_window ticks) .. 1 (aggressive_attacks or more)."""
        while self.attack_ticks and self.tick - self.attack_ticks[0] > self.aggression_window:
            self.attack_ticks.popleft()
        return min(1.0, len(self.attack_ticks) / self.aggressive_attacks)

    @staticmethod
    def _reaches(me: Fighter, low: bool) -> bool:
        """Will this attack reach when it comes out? The opponent's body, or the arm of its attack if that attack
        lasts until then (an arm that will be gone doesn't count: attack_would_reach would)."""
        atk = me.get_attack(0, low)
        opp = me.opponent
        if atk is None or opp is None or opp.is_knocked_down:
            return False
        box = me.attack_hitbox(atk)
        if overlaps(box, opp.hurtbox):
            return True
        return (opp.extra_hurtbox_active and opp.recovery_ticks_left > atk.startup_ticks
                and opp.is_hit_by(box))

    def _attack(self, me: Fighter, opp_crouching: bool) -> Optional[Command]:
        """The attack that reaches (the low stab against a standing opponent, low_share), or None."""
        reach_low, reach_mid = self._reaches(me, True), self._reaches(me, False)
        if not (reach_low or reach_mid):
            return None
        low = reach_low and (not reach_mid or (not opp_crouching and self._roll(self.low_share)))
        return Command(attack=0, crouch=low)

    def get_command(self, me: Fighter) -> Command:
        opp = me.opponent
        if opp is None:
            return Command()
        self.tick += 1
        self.punish_left -= 1                      # the attack it wants to punish goes on, also while it is stunned
        self.seen.append(_Seen(me, opp))
        toward = 1.0 if opp.x >= me.x else -1.0

        if me.follow_up_available:
            if not self.fu_decided:
                self.fu_decided = True
                self.fu_go = self._roll(self.follow_up_on_block_chance if me.follow_up_after_block_open
                                        else self.follow_up_chance)
            if self.fu_go:
                return Command(follow_up=True)
        else:
            self.fu_decided = False
        if not me.can_act or me.is_attacking:
            if me.is_blockstun:
                self.was_blockstun = True
            elif me.is_hitstun or me.is_knocked_down or me.is_attacking:
                self.was_blockstun = False
            return Command(guard=True, crouch=True)
        if self.was_blockstun:                     # blockstun just ended: our turn?
            self.was_blockstun = False
            fastest = min(a.startup_ticks for a in me.data.attacks + me.data.crouch_attacks)
            punishable = opp.attack_phase == RECOVERY and opp.recovery_ticks_left > fastest   # frame data
            if not punishable and (opp.follow_up_available or opp.attack_phase in (STARTUP, ACTIVE)):
                self.mode = "neutral"              # its follow-up (or next attack) is coming: keep guarding
                self.neutral_left, self.neutral_plan = self.neutral_ticks, (0, True)
                return Command(guard=True, crouch=True)
            if punishable or self._roll(self.turn_chance * (1.0 - self.aggression())):
                cmd = self._attack(me, opp.is_crouching)
                if cmd is not None:
                    self.mode = "neutral"
                    return cmd
        if len(self.seen) < self.seen.maxlen:     # round start: nothing seen yet
            return Command()
        d = self.seen[0]

        fastest = min(a.startup_ticks for a in me.data.attacks + me.data.crouch_attacks)
        if (d.attacking or d.recovery) and d.serial != self.last_serial:   # a new attack: react once
            self.last_serial = d.serial
            self.attack_ticks.append(self.tick)
            left_now = d.ticks_left - self.reaction
            if (d.whiff and not d.follow_up and left_now > fastest + 2
                    and self._roll(self.whiff_punish_chance)):
                self.mode, self.punish_left = "punish", left_now
            elif d.attacking and self._roll(self.block_chance):
                self.mode, self.block_low = "block", d.low
            elif d.recovery and left_now > fastest and self._roll(self.whiff_punish_chance):
                self.mode, self.punish_left = "punish", left_now
            else:
                self.mode = "neutral"
        if self.mode == "block":
            if d.attacking:
                return Command(guard=True, crouch=True)
            left_now = d.ticks_left - self.reaction
            if d.recovery and left_now > fastest and self._roll(self.whiff_punish_chance):
                self.mode, self.punish_left = "punish", left_now
            else:
                self.mode = "neutral"
        if self.mode == "punish":
            if self.punish_left > fastest:             # the attack still lands in its recovery
                cmd = self._attack(me, d.crouching)
                if cmd is not None:
                    self.mode = "neutral"
                    return cmd
                return Command(move_x=toward)
            self.mode = "neutral"                      # too late: guard instead
            self.neutral_left, self.neutral_plan = self.neutral_ticks, (0, True)
        return self._neutral(me, opp, d, toward)

    def _neutral(self, me: Fighter, opp: Fighter, d: _Seen, toward: float) -> Command:
        self.neutral_left -= 1
        if self.neutral_left <= 0:
            self.neutral_left = self.neutral_ticks
            threatened = opp.attack_would_reach(0, False) or opp.attack_would_reach(0, True)
            agg = self.aggression()
            if threatened or self._reaches(me, False) or self._reaches(me, True):
                busy = d.attacking or d.recovery          # don't poke into an attack it can see
                if not busy and self._roll(self.poke_chance * (1.0 - 0.8 * agg)):
                    cmd = self._attack(me, d.crouching)
                    if cmd is not None:
                        self.neutral_plan = (0, False)
                        return cmd
                if self._roll(self.guard_chance + (self.max_guard_chance - self.guard_chance) * agg):
                    self.neutral_plan = (0, True)
                elif threatened and self._roll(self.back_off_chance):
                    self.neutral_plan = (-1, False)      # walking back also blocks (standing)
                else:
                    self.neutral_plan = (0, False)
            else:                                         # don't walk into attack spam
                self.neutral_plan = (1 if self._roll(self.approach_chance * (1.0 - agg)) else 0, False)
        move, guard = self.neutral_plan
        if guard:
            return Command(guard=True, crouch=True)
        return Command(move_x=move * toward)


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
