"""Game data: attacks, characters and the stage.

The numbers are a copy of what the Unity project uses:
  - Assets/Data/Character/Myrmillo/Myrmillo.asset   (CharacterData + AttackData)
  - Assets/Prefabs/Myrmillo.prefab                  (scale 1.5, BoxCollider2D 0.15 wide)
  - Assets/Scenes/FightingScene.unity                (walls at x = +-1.58, 0.6 wide; spawns at x = +-0.5)

`load_character_asset` reads a CharacterData .asset file directly, so the simulator can follow edits
made in Unity. `tests/run_tests.py` checks that the built-in MYRMILLO still matches the asset file.
"""
from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import List, Optional, Tuple

Vec2 = Tuple[float, float]

_F32 = struct.Struct("<f")


def _as_float32(obj) -> None:
    """Round every decimal number of a data object to float32, as Unity stores it (a C# float field).

    Without this, 0.4 or 0.18 stay double precision here, and e.g. 0.18 / 7 (the follow-up's slide per tick) or
    0.4 * dt (walking back) can come out one float32 step from Unity's 0.18f / 7 and 0.4f * dt. Usually the step
    disappears when it is added to the position, but not always (found 18 Dec 2026 in recorded matches)."""
    def f32(v: float) -> float:
        return _F32.unpack(_F32.pack(v))[0]

    for fl in fields(obj):
        v = getattr(obj, fl.name)
        if isinstance(v, float):
            object.__setattr__(obj, fl.name, f32(v))
        elif isinstance(v, tuple) and v and all(isinstance(x, float) for x in v):
            object.__setattr__(obj, fl.name, tuple(f32(x) for x in v))

MID, LOW = 0, 1          # AttackHeight
TICKS_PER_SECOND = 60
DT = 1.0 / TICKS_PER_SECOND


@dataclass(frozen=True)
class AttackData:
    name: str
    height: int = MID
    startup_ticks: int = 0
    active_ticks: int = 0
    recovery_ticks: int = 0
    hitbox_offset: Vec2 = (0.0, 0.0)
    hitbox_size: Vec2 = (0.0, 0.0)
    extra_hurtbox_offset: Vec2 = (0.0, 0.0)
    extra_hurtbox_size: Vec2 = (0.0, 0.0)
    extra_hurtbox_start_tick: int = 0
    extra_hurtbox_end_tick: int = 0
    forward_move: float = 0.0
    move_start_tick: int = 1
    move_end_tick: int = 0
    damage: int = 0
    chip_damage: int = 0
    hit_stun_ticks: int = 0
    block_stun_ticks: int = 0
    hit_pushback: float = 0.0
    block_pushback: float = 0.0
    can_follow_up: bool = False
    knockdown: bool = False
    knockdown_down_ticks: int = 0
    counter_damage_multiplier: float = 1.0
    counter_hit_bonus_stun: int = 0
    punish_damage_multiplier: float = 1.0
    punish_counter_bonus_stun: int = 0

    @property
    def is_valid(self) -> bool:
        return self.active_ticks > 0

    @property
    def has_extra_hurtbox(self) -> bool:
        return self.extra_hurtbox_size[0] > 0 and self.extra_hurtbox_size[1] > 0

    def __post_init__(self) -> None:
        _as_float32(self)

    @property
    def total_ticks(self) -> int:
        return self.startup_ticks + self.active_ticks + self.recovery_ticks


@dataclass(frozen=True)
class CharacterData:
    name: str
    max_health: int = 100
    forward_speed: float = 1.0
    backward_speed: float = 1.0
    hurtbox_offset: Vec2 = (0.0, 0.155)
    hurtbox_size: Vec2 = (0.15, 0.31)
    crouch_hurtbox_offset: Vec2 = (0.0, 0.105)
    crouch_hurtbox_size: Vec2 = (0.15, 0.21)
    attacks: Tuple[AttackData, ...] = ()
    crouch_attacks: Tuple[AttackData, ...] = ()
    follow_up: Optional[AttackData] = None
    follow_up_window_ticks: int = 8
    knockdown_fall_ticks: int = 20
    knockdown_down_ticks: int = 20
    knockdown_get_up_ticks: int = 18
    # From the prefab: transform scale and the body collider (used for walls and body pushing)
    scale: float = 1.5
    body_width: float = 0.15

    def __post_init__(self) -> None:
        _as_float32(self)

    @property
    def has_follow_up(self) -> bool:
        return self.follow_up is not None and self.follow_up.is_valid

    @property
    def body_half_width(self) -> float:
        return self.body_width * self.scale / 2.0


@dataclass(frozen=True)
class Stage:
    """Inner edges of the two walls and the spawn points (FightingScene)."""
    left_wall_inner: float = -1.58 + 0.3    # leftWall.bounds.max.x
    right_wall_inner: float = 1.58 - 0.3    # rightWall.bounds.min.x
    p1_spawn: Vec2 = (-0.5, 0.2)
    p2_spawn: Vec2 = (0.5, 0.2)

    def limits(self, half_width: float) -> Tuple[float, float]:
        return self.left_wall_inner + half_width, self.right_wall_inner - half_width


STAB = AttackData(
    name="stab", height=MID, startup_ticks=6, active_ticks=3, recovery_ticks=9,
    hitbox_offset=(0.105, 0.156), hitbox_size=(0.1, 0.1),
    extra_hurtbox_offset=(0.1, 0.156), extra_hurtbox_size=(0.08, 0.05),
    extra_hurtbox_start_tick=6, extra_hurtbox_end_tick=0,
    forward_move=0.0, move_start_tick=1, move_end_tick=0,
    damage=4, chip_damage=1, hit_stun_ticks=13, block_stun_ticks=8,
    hit_pushback=0.05, block_pushback=0.1, can_follow_up=True, knockdown=False,
    counter_damage_multiplier=1.2, counter_hit_bonus_stun=4,
    punish_damage_multiplier=2.0, punish_counter_bonus_stun=8,
)
LOW_STAB = AttackData(
    name="low stab", height=LOW, startup_ticks=5, active_ticks=2, recovery_ticks=7,
    hitbox_offset=(0.105, 0.1), hitbox_size=(0.1, 0.1),
    extra_hurtbox_offset=(0.1, 0.09), extra_hurtbox_size=(0.08, 0.06),   # the low sword arm (since 29 Nov 2026)
    extra_hurtbox_start_tick=0, extra_hurtbox_end_tick=0,
    forward_move=0.0, move_start_tick=1, move_end_tick=0,
    damage=3, chip_damage=1, hit_stun_ticks=13, block_stun_ticks=8,   # 4 until 1 Dec 2026 (see MYRMILLO_FREEZE_V1)
    hit_pushback=0.02, block_pushback=0.04, can_follow_up=True, knockdown=False,
    counter_damage_multiplier=1.1, counter_hit_bonus_stun=4,
    punish_damage_multiplier=2.0, punish_counter_bonus_stun=8,
)
# The follow-up. Called "heavy slash" until 20 Dec 2026 (renamed in Myrmillo.asset; same numbers, same dataHash):
# logs recorded before then name it "heavy slash", which rl/tests/parity.py treats as the same move.
SHIELD_BASH = AttackData(
    name="shield bash", height=MID, startup_ticks=4, active_ticks=3, recovery_ticks=20,
    hitbox_offset=(0.12, 0.156), hitbox_size=(0.14, 0.12),
    extra_hurtbox_offset=(0.1, 0.15), extra_hurtbox_size=(0.3, 0.2),
    extra_hurtbox_start_tick=1, extra_hurtbox_end_tick=0,
    forward_move=0.18, move_start_tick=1, move_end_tick=0,
    damage=15, chip_damage=2, hit_stun_ticks=20, block_stun_ticks=10,
    hit_pushback=0.15, block_pushback=0.1, can_follow_up=False, knockdown=True,
    counter_damage_multiplier=1.2, counter_hit_bonus_stun=2,
    punish_damage_multiplier=1.5, punish_counter_bonus_stun=4,
)

HEAVY_SLASH = SHIELD_BASH   # the old name, kept for scripts that still import it

MYRMILLO = CharacterData(
    name="Myrmillo", max_health=100, forward_speed=0.5, backward_speed=0.4,
    hurtbox_offset=(0.005, 0.155), hurtbox_size=(0.15, 0.31),
    crouch_hurtbox_offset=(0.0, 0.105), crouch_hurtbox_size=(0.15, 0.21),
    attacks=(STAB,), crouch_attacks=(LOW_STAB,), follow_up=SHIELD_BASH,
    follow_up_window_ticks=8, knockdown_fall_ticks=20, knockdown_down_ticks=20, knockdown_get_up_ticks=18,
    scale=1.5, body_width=0.15,
)

# Earlier versions of Myrmillo, only for replaying match logs recorded with them (rl/tests/parity.py).
# Training uses MYRMILLO / the asset.
#   FREEZE_V1  "freeze the game" commit d60018fc (25 Nov): low stab 4 damage, no extended hurtbox   (dataHash f1f5ed53)
#   AGENTS_V1  "first agents" commit 48ef8939 (29 Nov): low stab 4 damage, with the extended hurtbox (dataHash 1911dded)
MYRMILLO_AGENTS_V1 = replace(MYRMILLO, crouch_attacks=(replace(LOW_STAB, damage=4),))
MYRMILLO_FREEZE_V1 = replace(MYRMILLO, crouch_attacks=(replace(LOW_STAB, damage=4, extra_hurtbox_offset=(0.0, 0.0),
                                                               extra_hurtbox_size=(0.0, 0.0)),))

DEFAULT_STAGE = Stage()

# ---------------------------------------------------------------------------------------------
# Reading a Unity CharacterData .asset (serialized YAML) without a YAML library
# ---------------------------------------------------------------------------------------------

_ATTACK_FIELDS = {
    "name": ("name", str), "height": ("height", int),
    "startupTicks": ("startup_ticks", int), "activeTicks": ("active_ticks", int), "recoveryTicks": ("recovery_ticks", int),
    "hitboxOffset": ("hitbox_offset", "vec"), "hitboxSize": ("hitbox_size", "vec"),
    "extraHurtboxOffset": ("extra_hurtbox_offset", "vec"), "extraHurtboxSize": ("extra_hurtbox_size", "vec"),
    "extraHurtboxStartTick": ("extra_hurtbox_start_tick", int), "extraHurtboxEndTick": ("extra_hurtbox_end_tick", int),
    "forwardMove": ("forward_move", float), "moveStartTick": ("move_start_tick", int), "moveEndTick": ("move_end_tick", int),
    "damage": ("damage", int), "chipDamage": ("chip_damage", int),
    "hitStunTicks": ("hit_stun_ticks", int), "blockStunTicks": ("block_stun_ticks", int),
    "hitPushback": ("hit_pushback", float), "blockPushback": ("block_pushback", float),
    "canFollowUp": ("can_follow_up", "bool"), "knockdown": ("knockdown", "bool"),
    "knockdownDownTicks": ("knockdown_down_ticks", int),
    "counterDamageMultiplier": ("counter_damage_multiplier", float), "counterHitBonusStun": ("counter_hit_bonus_stun", int),
    "punishDamageMultiplier": ("punish_damage_multiplier", float), "punishCounterBonusStun": ("punish_counter_bonus_stun", int),
}
_CHAR_FIELDS = {
    "displayName": ("name", str), "maxHealth": ("max_health", int),
    "forwardSpeed": ("forward_speed", float), "backwardSpeed": ("backward_speed", float),
    "hurtboxOffset": ("hurtbox_offset", "vec"), "hurtboxSize": ("hurtbox_size", "vec"),
    "crouchHurtboxOffset": ("crouch_hurtbox_offset", "vec"), "crouchHurtboxSize": ("crouch_hurtbox_size", "vec"),
    "followUpWindowTicks": ("follow_up_window_ticks", int),
    "knockdownFallTicks": ("knockdown_fall_ticks", int), "knockdownDownTicks": ("knockdown_down_ticks", int),
    "knockdownGetUpTicks": ("knockdown_get_up_ticks", int),
}
_VEC = re.compile(r"\{x:\s*([-\d.eE+]+),\s*y:\s*([-\d.eE+]+)\}")


def _convert(raw: str, kind):
    raw = raw.strip()
    if kind == "vec":
        m = _VEC.match(raw)
        return (float(m.group(1)), float(m.group(2))) if m else (0.0, 0.0)
    if kind == "bool":
        return raw not in ("0", "false", "False", "")
    return kind(raw)


def load_character_asset(path: str | Path, scale: float = 1.5, body_width: float = 0.15) -> CharacterData:
    """Parse a CharacterData ScriptableObject (.asset). Scale and body width come from the prefab."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    char: dict = {}
    attacks: dict = {"attacks": [], "crouchAttacks": []}
    follow_up: dict = {}
    section = None          # "attacks" / "crouchAttacks" / "followUp"
    current: Optional[dict] = None
    for line in lines:
        if not line.startswith("  ") or line.startswith("   ") and section is None:
            continue
        top = re.match(r"^  (\w+):\s*(.*)$", line)
        if top:   # a top-level field of the MonoBehaviour (2 spaces)
            key, value = top.group(1), top.group(2)
            if key in ("attacks", "crouchAttacks"):
                section, current = key, None
                continue
            if key == "followUp":
                section, current = "followUp", follow_up
                continue
            section, current = None, None
            if key in _CHAR_FIELDS:
                f, kind = _CHAR_FIELDS[key]
                char[f] = _convert(value, kind)
            continue
        if section in ("attacks", "crouchAttacks"):
            item = re.match(r"^  - (\w+):\s*(.*)$", line)
            if item:
                current = {}
                attacks[section].append(current)
                key, value = item.group(1), item.group(2)
            else:
                m = re.match(r"^    (\w+):\s*(.*)$", line)
                if not m or current is None:
                    continue
                key, value = m.group(1), m.group(2)
        elif section == "followUp":
            m = re.match(r"^    (\w+):\s*(.*)$", line)
            if not m:
                continue
            key, value = m.group(1), m.group(2)
        else:
            continue
        if key in _ATTACK_FIELDS:
            f, kind = _ATTACK_FIELDS[key]
            current[f] = _convert(value, kind)

    def make(d: dict) -> AttackData:
        return AttackData(**d)

    fu = make(follow_up) if follow_up else None
    return CharacterData(
        attacks=tuple(make(a) for a in attacks["attacks"]),
        crouch_attacks=tuple(make(a) for a in attacks["crouchAttacks"]),
        follow_up=fu if fu is not None and fu.is_valid else None,
        scale=scale, body_width=body_width, **char,
    )


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_character() -> CharacterData:
    """The Myrmillo asset from the Unity project if it can be read, else the built-in copy."""
    asset = repo_root() / "Assets" / "Data" / "Character" / "Myrmillo" / "Myrmillo.asset"
    if asset.exists():
        try:
            return load_character_asset(asset)
        except Exception:   # pragma: no cover - fall back to the built-in numbers
            pass
    return MYRMILLO
