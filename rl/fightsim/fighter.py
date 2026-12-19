"""Python port of BaseFighter.cs + Fighter.cs (the rules of one fighter).

The tick is split into the same phases as in Unity, and the RoundManager port (match.py) runs each phase for
both fighters before the next one:  read_command -> advance -> collect_hits -> (hits applied) -> move ->
separate_bodies -> commit_move.  Names follow the C# code so the two can be compared line by line.
"""
from __future__ import annotations

import dataclasses
from struct import Struct
from typing import Callable, List, Optional, Tuple

from .data import DT, LOW, AttackData, CharacterData, Stage

# Unity does all position and box math in 32-bit floats. Hits are strict rectangle overlaps, so a 64-bit result
# can turn an exact touch into a miss (or a hit) where Unity does the opposite. f32() rounds like a C# float.
_F32 = Struct("f")


def f32(v: float) -> float:
    return _F32.unpack(_F32.pack(v))[0]


DT32 = f32(DT)   # Time.fixedDeltaTime = 1/60f


def _f32_fields(obj):
    """A copy of a data object with every float (and float pair) rounded to float32."""
    changes = {}
    for fl in dataclasses.fields(obj):
        v = getattr(obj, fl.name)
        if isinstance(v, float):
            changes[fl.name] = f32(v)
        elif isinstance(v, tuple) and v and all(isinstance(e, float) for e in v):
            changes[fl.name] = tuple(f32(e) for e in v)
        elif isinstance(v, AttackData):
            changes[fl.name] = _f32_fields(v)
        elif isinstance(v, tuple) and v and all(isinstance(e, AttackData) for e in v):
            changes[fl.name] = tuple(_f32_fields(e) for e in v)
    return dataclasses.replace(obj, **changes)

Rect = Tuple[float, float, float, float]   # x_min, y_min, x_max, y_max

# HitType
HIT_NONE, BLOCKED, NORMAL, COUNTER, PUNISH_COUNTER = 0, 1, 2, 3, 4
HIT_NAMES = ["None", "Blocked", "Normal", "Counter", "PunishCounter"]
# AttackPhase
PHASE_NONE, STARTUP, ACTIVE, RECOVERY = 0, 1, 2, 3
# Fighter state
IDLE, ATTACKING = 0, 1

FOLLOW_UP_INDEX = -2
FACING_DEADZONE = 0.05


def overlaps(a: Rect, b: Rect) -> bool:
    """UnityEngine.Rect.Overlaps (strict comparisons)."""
    return b[2] > a[0] and b[0] < a[2] and b[3] > a[1] and b[1] < a[3]


def approximately(a: float, b: float) -> bool:
    """Mathf.Approximately."""
    return abs(b - a) < max(1e-6 * max(abs(a), abs(b)), 1.1754944e-38 * 8)


def round_half_even(v: float) -> int:
    """Mathf.RoundToInt (banker's rounding, like Python's round)."""
    return int(round(v))


class Command:
    """FighterCommand. attack -1 = none."""
    __slots__ = ("move_x", "attack", "crouch", "guard", "follow_up")

    def __init__(self, move_x: float = 0.0, attack: int = -1, crouch: bool = False,
                 guard: bool = False, follow_up: bool = False):
        self.move_x = move_x
        self.attack = attack
        self.crouch = crouch
        self.guard = guard
        self.follow_up = follow_up

    def __repr__(self) -> str:
        return f"Command(move_x={self.move_x}, attack={self.attack}, crouch={self.crouch}, guard={self.guard}, follow_up={self.follow_up})"


NO_COMMAND = Command()


class Health:
    __slots__ = ("max", "current")

    def __init__(self, maximum: int):
        self.max = max(1, maximum)
        self.current = self.max

    @property
    def is_ko(self) -> bool:
        return self.current <= 0

    def take_damage(self, amount: int) -> None:
        if self.is_ko:
            return
        self.current = max(0, self.current - amount)

    def reset(self) -> None:
        self.current = self.max


class PendingHit:
    __slots__ = ("target", "attacker", "attack", "attacker_x")

    def __init__(self, target: "Fighter", attacker: "Fighter", attack: AttackData, attacker_x: float):
        self.target = target
        self.attacker = attacker
        self.attack = attack
        self.attacker_x = attacker_x


class Fighter:
    def __init__(self, data: CharacterData, stage: Stage, name: str = "P"):
        self.data = _f32_fields(data)
        self.stage = stage
        self.name = name
        self.health = Health(data.max_health)
        self.opponent: Optional[Fighter] = None
        self.controller = None            # object with get_command(fighter) -> Command
        self.input_locked = False
        self.hit_received: List[Callable[[int, AttackData], None]] = []   # BaseFighter.HitReceived

        self.half_width = f32(f32(f32(data.body_width) * f32(data.scale)) / 2.0)   # collider bounds.extents.x
        self.left_wall = f32(stage.left_wall_inner)     # leftWall.bounds.max.x
        self.right_wall = f32(stage.right_wall_inner)   # rightWall.bounds.min.x
        self.min_x = f32(self.left_wall + self.half_width)
        self.max_x = f32(self.right_wall - self.half_width)
        self.start_x, self.start_y = 0.0, 0.0
        self.start_facing_right = True
        self.x, self.y = 0.0, 0.0
        self.facing_right = True
        self.attack_serial = 0
        self.cmd = NO_COMMAND
        self.follow_up_after_block = False
        self._reset_state()

    # ------------------------------------------------------------------ setup / reset
    def set_start(self, x: float, y: float, face_right: bool) -> None:
        x, y = f32(x), f32(y)
        self.start_x, self.start_y, self.start_facing_right = x, y, face_right
        self.x, self.y = x, y
        self.planned_x = self.last_x = x
        self.facing_right = face_right

    def _reset_state(self) -> None:
        self.is_hitstun = False
        self.is_blockstun = False
        self.stun_ticks = 0
        self.stun_started_this_tick = False
        self.knockdown_ticks = 0
        self.knockdown_started_this_tick = False
        self.down_ticks = 0
        self.push_ticks_left = 0
        self.push_per_tick = 0.0
        # Fighter.OnInterrupted
        self.state = IDLE
        self.current_attack: Optional[AttackData] = None
        self.current_attack_index = -1
        self.attack_tick = 0
        self.hit_this_attack = False
        self.follow_up_ticks_left = 0
        # Fighter.OnResetFighter
        self.crouching = False
        self.velocity_x = 0.0
        self.move_input_x = 0.0
        self.planned_x = self.last_x = self.x

    def reset_fighter(self) -> None:
        """BaseFighter.ResetFighter (round start)."""
        self.x, self.y = self.start_x, self.start_y
        self.facing_right = self.start_facing_right
        self._reset_state()
        self.planned_x = self.last_x = self.x
        self.health.reset()

    # ------------------------------------------------------------------ state queries
    @property
    def is_ko(self) -> bool:
        return self.health.is_ko

    @property
    def is_stunned(self) -> bool:
        return self.is_hitstun or self.is_blockstun

    @property
    def is_knocked_down(self) -> bool:
        return self.knockdown_ticks > 0

    @property
    def stun_ticks_left(self) -> int:
        if self.is_knocked_down:
            return self.knockdown_ticks
        return self.stun_ticks if self.is_stunned else 0

    @property
    def can_act(self) -> bool:
        return not self.is_stunned and not self.is_knocked_down

    @property
    def is_attacking(self) -> bool:
        return self.state == ATTACKING

    @property
    def is_crouching(self) -> bool:
        return self.crouching

    @property
    def has_follow_up(self) -> bool:
        return self.data.has_follow_up

    @property
    def follow_up_available(self) -> bool:
        return self.follow_up_ticks_left > 0 and self.data.has_follow_up and self.can_act

    @property
    def follow_up_ticks(self) -> int:   # FollowUpTicksLeft
        return self.follow_up_ticks_left if self.follow_up_available else 0

    @property
    def follow_up_after_block_open(self) -> bool:   # FollowUpAfterBlock
        return self.follow_up_available and self.follow_up_after_block

    @property
    def is_follow_up(self) -> bool:
        return self.state == ATTACKING and self.current_attack_index == FOLLOW_UP_INDEX

    @property
    def hitbox_active(self) -> bool:
        a = self.current_attack
        return (self.state == ATTACKING and a is not None and self.attack_tick > a.startup_ticks
                and self.attack_tick <= a.startup_ticks + a.active_ticks)

    @property
    def attack_phase(self) -> int:
        a = self.current_attack
        if self.state != ATTACKING or a is None:
            return PHASE_NONE
        if self.attack_tick <= a.startup_ticks:
            return STARTUP
        if self.attack_tick <= a.startup_ticks + a.active_ticks:
            return ACTIVE
        return RECOVERY

    @property
    def recovery_ticks_left(self) -> int:
        if self.state == ATTACKING and self.current_attack is not None:
            return max(0, self.current_attack.total_ticks - self.attack_tick)
        return 0

    @property
    def move_dir_relative(self) -> float:
        if abs(self.velocity_x) < 0.01:
            return 0.0
        return 1.0 if (self.velocity_x > 0.0) == self.facing_right else -1.0

    # ------------------------------------------------------------------ boxes
    def local_box_to_world(self, offset, size) -> Rect:
        # BaseFighter.LocalBoxToWorld + new Rect(center - size / 2, size), in float32 like Unity
        s = self.data.scale
        sx = s if self.facing_right else -s
        cx = f32(self.x + f32(offset[0] * sx))
        cy = f32(self.y + f32(offset[1] * s))
        w = abs(f32(size[0] * sx))
        h = abs(f32(size[1] * s))
        x_min = f32(cx - w / 2.0)
        y_min = f32(cy - h / 2.0)
        return (x_min, y_min, f32(x_min + w), f32(y_min + h))

    @property
    def hurtbox(self) -> Rect:
        d = self.data
        if self.crouching:
            return self.local_box_to_world(d.crouch_hurtbox_offset, d.crouch_hurtbox_size)
        return self.local_box_to_world(d.hurtbox_offset, d.hurtbox_size)

    @property
    def extra_hurtbox_active(self) -> bool:
        a = self.current_attack
        if self.state != ATTACKING or a is None or not a.has_extra_hurtbox:
            return False
        end = a.extra_hurtbox_end_tick if a.extra_hurtbox_end_tick > 0 else a.total_ticks
        return a.extra_hurtbox_start_tick <= self.attack_tick <= end

    def is_hit_by(self, hitbox: Rect) -> bool:
        if self.is_knocked_down:
            return False
        if overlaps(hitbox, self.hurtbox):
            return True
        if self.extra_hurtbox_active:
            a = self.current_attack
            return overlaps(hitbox, self.local_box_to_world(a.extra_hurtbox_offset, a.extra_hurtbox_size))
        return False

    def get_attack(self, index: int, crouching_attack: bool = False) -> Optional[AttackData]:
        lst = self.data.crouch_attacks if crouching_attack else self.data.attacks
        if index < 0 or index >= len(lst):
            return None
        return lst[index]

    def attack_hitbox(self, atk: AttackData) -> Rect:
        return self.local_box_to_world(atk.hitbox_offset, atk.hitbox_size)

    def attack_would_reach(self, index: int, crouching_attack: bool = False) -> bool:
        atk = self.get_attack(index, crouching_attack)
        return atk is not None and self.opponent is not None and self.opponent.is_hit_by(self.attack_hitbox(atk))

    # ------------------------------------------------------------------ walls
    def clamp_to_stage(self, x: float) -> float:
        return min(max(x, self.min_x), self.max_x)

    def is_against_wall(self, direction: float) -> bool:
        touching = 0.001
        if direction > 0.0:
            return self.x >= f32(f32(self.right_wall - self.half_width) - touching)
        return self.x <= f32(f32(self.left_wall + self.half_width) + touching)

    def shift_planned(self, dx: float) -> None:
        self.planned_x = self.clamp_to_stage(f32(self.planned_x + dx))

    # ------------------------------------------------------------------ blocking
    def _is_holding_back(self, input_x: float) -> bool:
        if abs(input_x) <= 0.1:
            return False
        return (input_x > 0.0) != self.facing_right

    @property
    def wants_to_block(self) -> bool:
        return self.cmd.guard or self._is_holding_back(self.move_input_x)

    def _can_block(self, atk: AttackData) -> bool:
        return atk.height != LOW or self.crouching

    # ------------------------------------------------------------------ getting hit
    def receive_hit(self, atk: AttackData, attacker_x: float, attacker: Optional["Fighter"] = None) -> int:
        if self.is_ko or self.is_knocked_down:
            return HIT_NONE
        phase = self.attack_phase
        blocked = (not self.is_hitstun) and self.state == IDLE and self.wants_to_block and self._can_block(atk)
        push_dir = 1.0 if self.x >= attacker_x else -1.0
        if blocked:
            hit_type = BLOCKED
            if atk.chip_damage > 0:
                self.health.take_damage(atk.chip_damage)
            self.is_hitstun = False
            self.is_blockstun = True
            self.stun_ticks = atk.block_stun_ticks
            self.stun_started_this_tick = True
            self._apply_pushback(push_dir, atk.block_pushback, atk.block_stun_ticks, attacker)
        else:
            damage, stun = atk.damage, atk.hit_stun_ticks
            if phase in (STARTUP, ACTIVE):
                hit_type = COUNTER
                damage = round_half_even(damage * _safe_mult(atk.counter_damage_multiplier))
                stun += atk.counter_hit_bonus_stun
            elif phase == RECOVERY:
                hit_type = PUNISH_COUNTER
                damage = round_half_even(damage * _safe_mult(atk.punish_damage_multiplier))
                stun += atk.punish_counter_bonus_stun
            else:
                hit_type = NORMAL
            self.health.take_damage(damage)
            self.is_hitstun = True
            self.is_blockstun = False
            self.stun_ticks = stun
            self.stun_started_this_tick = True
            self._apply_pushback(push_dir, atk.hit_pushback, atk.hit_stun_ticks, attacker)
            if atk.knockdown:
                self._start_knockdown(atk)
        self._on_interrupted()
        for cb in self.hit_received:
            cb(hit_type, atk)
        if attacker is not None and attacker is not self:
            attacker._on_hit_landed(hit_type, atk)
        return hit_type

    def _on_interrupted(self) -> None:
        self.state = IDLE
        self.current_attack = None
        self.current_attack_index = -1
        self.attack_tick = 0
        self.hit_this_attack = False
        self.follow_up_ticks_left = 0

    def _on_hit_landed(self, hit_type: int, atk: AttackData) -> None:
        if hit_type == HIT_NONE:
            return
        if not self.can_act or atk is None or not atk.can_follow_up or not self.data.has_follow_up:
            return
        self.follow_up_ticks_left = self.data.follow_up_window_ticks
        self.follow_up_after_block = hit_type == BLOCKED

    def _start_knockdown(self, atk: AttackData) -> None:
        self.is_hitstun = False
        self.is_blockstun = False
        self.stun_ticks = 0
        d = self.data
        self.down_ticks = atk.knockdown_down_ticks if atk.knockdown_down_ticks > 0 else d.knockdown_down_ticks
        self.knockdown_ticks = max(1, d.knockdown_fall_ticks + self.down_ticks + d.knockdown_get_up_ticks)
        self.knockdown_started_this_tick = True

    def _tick_stun(self) -> None:
        if self.is_knocked_down:
            if self.knockdown_started_this_tick:
                self.knockdown_started_this_tick = False
            else:
                self.knockdown_ticks -= 1
        if not self.is_stunned:
            return
        if self.stun_started_this_tick:
            self.stun_started_this_tick = False
            return
        self.stun_ticks -= 1
        if self.stun_ticks <= 0:
            self.is_hitstun = False
            self.is_blockstun = False

    def _apply_pushback(self, direction: float, distance: float, ticks: int, attacker: Optional["Fighter"]) -> None:
        if attacker is not None and attacker is not self and self.is_against_wall(direction):
            attacker._start_push(-direction, distance, ticks)
        else:
            self._start_push(direction, distance, ticks)

    def _start_push(self, direction: float, distance: float, ticks: int) -> None:
        self.push_ticks_left = max(1, ticks)
        self.push_per_tick = f32(f32(direction * distance) / self.push_ticks_left)

    def _consume_push(self) -> float:
        if self.push_ticks_left <= 0:
            return 0.0
        self.push_ticks_left -= 1
        return self.push_per_tick

    # ------------------------------------------------------------------ tick phases
    def read_command(self) -> None:
        cmd = self.controller.get_command(self) if self.controller is not None else NO_COMMAND
        if self.input_locked:
            cmd = NO_COMMAND
        self.cmd = cmd
        self.move_input_x = cmd.move_x

    def advance(self) -> None:
        cmd = self.cmd
        if self.state == ATTACKING and self.attack_tick >= self.current_attack.total_ticks:
            self.state = IDLE
            self.current_attack = None
            self.current_attack_index = -1

        if self.is_knocked_down:
            self.crouching = False
        elif self.state == IDLE and not self.is_hitstun:
            self.crouching = cmd.crouch

        if cmd.follow_up and self.follow_up_available:
            self.crouching = False
            self._start_attack(self.data.follow_up, FOLLOW_UP_INDEX)
        elif cmd.attack >= 0 and self.state == IDLE and self.can_act:
            atk = self.get_attack(cmd.attack, self.crouching)
            if atk is not None and atk.is_valid:
                self._start_attack(atk, cmd.attack)

        if self.follow_up_ticks_left > 0:
            self.follow_up_ticks_left -= 1

        if self.state == ATTACKING:
            self.attack_tick += 1

    def _start_attack(self, atk: AttackData, index: int) -> None:
        self.state = ATTACKING
        self.current_attack = atk
        self.current_attack_index = index
        self.attack_tick = 0
        self.hit_this_attack = False
        self.follow_up_ticks_left = 0
        self.attack_serial += 1

    def collect_hits(self, hits: List[PendingHit]) -> None:
        opp = self.opponent
        if not self.hitbox_active or self.hit_this_attack or opp is None or opp is self:
            return
        if not opp.is_hit_by(self.attack_hitbox(self.current_attack)):
            return
        self.hit_this_attack = True
        hits.append(PendingHit(opp, self, self.current_attack, self.x))

    def _update_facing(self) -> None:
        if self.opponent is None:
            return
        dx = f32(self.opponent.x - self.x)
        if abs(dx) < FACING_DEADZONE:
            return
        self.facing_right = dx > 0.0

    def move(self) -> None:
        self._tick_stun()
        if self.state == IDLE and self.can_act:
            self._update_facing()

        x_in = self.move_input_x
        if self.state != IDLE or not self.can_act or self.crouching:
            self.velocity_x = 0.0
        elif abs(x_in) > 0.1:
            moving_forward = (x_in > 0.0) == self.facing_right
            speed = self.data.forward_speed if moving_forward else self.data.backward_speed
            self.velocity_x = speed if x_in > 0.0 else -speed
        else:
            self.velocity_x = 0.0

        self.last_x = self.x
        new_x = f32(self.x + f32(self.velocity_x * DT32))
        new_x = f32(new_x + self._attack_step())
        new_x = f32(new_x + self._consume_push())
        self.planned_x = self.clamp_to_stage(new_x)

    def _attack_step(self) -> float:
        a = self.current_attack
        if self.state != ATTACKING or a is None or a.forward_move == 0.0:
            return 0.0
        start = max(1, a.move_start_tick)
        end = a.move_end_tick if a.move_end_tick > 0 else a.startup_ticks + a.active_ticks
        if end < start or self.attack_tick < start or self.attack_tick > end:
            return 0.0
        per_tick = f32(a.forward_move / (end - start + 1))
        return per_tick if self.facing_right else -per_tick

    def commit_move(self) -> None:
        self.x = self.planned_x


def _safe_mult(m: float) -> float:
    return m if m > 0.0 else 1.0


def separate_bodies(a: Fighter, b: Fighter) -> None:
    """RoundManager.SeparateBodies: push overlapping bodies apart (the faster one pushes the slower).

    Rounding as in Unity's Mono runtime, which keeps C# float arithmetic in double precision and rounds to float32
    only at certain points: when a value is passed as a float argument or returned (Mathf.Max, ShiftPlanned's dx),
    stored in a field (PlannedX), or chosen by a ?: expression (leftGivesBack). Locals such as overlap stay double.
    Found 18 Dec 2026 by tracing Unity's positions every tick: this order matched all 6,364 traced ticks where the
    fighters touched; rounding every step to float32 left the pushed fighter one float32 step off on about 1 in 7."""
    a_is_left = a.last_x < b.last_x or (approximately(a.last_x, b.last_x) and a.facing_right)
    left, right = (a, b) if a_is_left else (b, a)
    min_gap = left.half_width + right.half_width                       # local: double

    def gap_overlap() -> float:
        return min_gap - (right.planned_x - left.planned_x)             # local: double

    overlap = gap_overlap()
    if overlap <= 0.0:
        return
    left_push = f32(max(0.0, f32(left.planned_x - left.last_x)))      # Mathf.Max(float, float)
    right_push = f32(max(0.0, f32(right.last_x - right.planned_x)))
    total = left_push + right_push
    left_gives_back = f32(right_push / total) if total > 0.0 else 0.5   # the ?: result
    left.shift_planned(f32(-overlap * left_gives_back))                # ShiftPlanned(float dx)
    right.shift_planned(f32(overlap * (1.0 - left_gives_back)))
    overlap = gap_overlap()
    if overlap > 0.0:
        left.shift_planned(f32(-overlap))
    overlap = gap_overlap()
    if overlap > 0.0:
        right.shift_planned(f32(overlap))
