"""Gymnasium environment for the fighting game (the agent's MDP, on the Python simulator).

MDP (the game runs the trained networks with the same rules: Assets/Scripts/NeuralOpponent.cs, FighterObservations.cs):
  episode      one round (episode="round", in training) or a whole first-to-2 match (episode="match")
  step         one decision, held for `decision_period` ticks (4 ticks = 15 decisions per second)
  action       MultiDiscrete([3, 2, 3]): move (stay / forward / back = block), crouch (no / yes),
               attack (none / attack / follow-up). The follow-up is masked unless it can come out
               (info["action_mask"], 3+2+3 booleans; info["flat_action_mask"] for the 18 joint actions)
  observation  47 numbers in [-1, 1], seen from the agent's side (+ = toward the opponent):
               time + health (3), distances + reach (5), both fighters (2 x 14), follow-up (4), opponent profile (7)
  reward       + damage dealt / max health, - damage taken / max health, +1 round win, -1 round loss,
               -0.5 for a draw by time-out (equal health), 0 for a double K.O. (optional knockdown bonus);
               unblocked hits cost unblocked_hit_penalty (1.5) x that penalty; blocked chip damage costs it x1
               (training and evaluation use the same reward; 1.0 = the reward before 17 Dec 2026)

Opponents: "dummy_idle", "dummy_block" (guards, then attacks back after blocking: always after a blocked follow-up),
"dummy_attack", "cpu" (baseline ScriptedCPU), "cpu_random" (new random CPU style every round), "cpu_random_fast"
(the same styles, deciding every 2-6 ticks instead of 4-16), "cpu_punisher" (PunisherCPU: blocks and punishes on
reaction, 2-5 ticks), "random", "self_play" (frozen snapshots of the agent itself, set by the trainer with
set_self_play_pool), "policy" (one fixed network, `opponent_policy`, e.g. another trained agent in evaluation) or
"curriculum":
  stage 0 idle dummy, 1 attack dummy, 2 block dummy, 3 random CPU,
  4 hard CPUs (HARD_LESSON: punisher, fast random CPU, random CPU; hard_stage=True, the default),
  5 self-play (self_play_share of the rounds against the snapshot pool, the rest against the scripted lessons),
sometimes an earlier stage. With hard_stage=False there is no hard stage: self-play is stage 4.
(Until 18 Dec 2026 stage 1 was the block and attack dummies together, 50/50: the agents trained before then have
one stage less, e.g. self-play was stage 4, or 3 without the hard stage.)
The trainer moves the curriculum with set_curriculum().

Self-play opponents: the newest snapshot (self_play_latest_share of the rounds) or an older one, picked uniformly.

A policy opponent sees the game exactly like the agent (its own 47 observations, opponent profile, decisions every
`decision_period` ticks, held in between): it is an AgentController whose decisions come from a network.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from fightsim import (ACTIVE, BLOCKED, COUNTER, DUMMY_ATTACK, DUMMY_BLOCK, DUMMY_IDLE, FAST_PERSONALITY_RANGES,
                      PUNISH_COUNTER, RECOVERY, STARTUP, Command, Match, OpponentProfile, PunisherCPU, RandomController,
                      ScriptedCPU, TrainingDummy, default_character)
from fightsim.fighter import Fighter
from fightsim.profile import COUNT as PROFILE_COUNT

FIGHTER_OBS = 14
OBS_SIZE = 3 + 5 + 2 * FIGHTER_OBS + 4 + PROFILE_COUNT   # 47, = FighterObservations.Size in the game
BRANCHES = (3, 2, 3) #3 for move options, 2 for crouch options, 3 for attack options
MOVE_STAY, MOVE_FORWARD, MOVE_BACK = 0, 1, 2
ATTACK_NONE, ATTACK_PRESS, ATTACK_FOLLOW_UP = 0, 1, 2
N_FLAT = BRANCHES[0] * BRANCHES[1] * BRANCHES[2]          # 18 joint actions (for DQN)

OPPONENTS = ("dummy_idle", "dummy_block", "dummy_attack", "cpu", "cpu_random", "cpu_random_fast", "cpu_punisher",
             "random", "self_play", "policy", "curriculum")
# curriculum stages (the hard stage only with hard_stage=True; self-play comes right after the last scripted stage)
STAGE_IDLE, STAGE_ATTACK_DUMMY, STAGE_BLOCK_DUMMY, STAGE_CPU, STAGE_HARD = 0, 1, 2, 3, 4
SELF_PLAY_STAGE = 5                                       # with hard_stage (4 without)
CURRICULUM_ROUND_SECONDS = (30.0, 45.0, 45.0, 100.0, 100.0, 100.0)   # round length per curriculum stage (+ self-play)
HARD_LESSON = {"cpu_punisher": 0.4, "cpu_random_fast": 0.4, "cpu_random": 0.2}   # hard-stage opponents
# self-play stage: which scripted lesson the non-self-play rounds use (stages 0, 1, 2, 3[, 4]); the two dummies share
# the 0.3 the block/attack-dummy stage had before the split
SCRIPTED_STAGE_WEIGHTS = (0.1, 0.15, 0.15, 0.3, 0.3)
SCRIPTED_STAGE_WEIGHTS_NO_HARD = (0.1, 0.2, 0.2, 0.5)


def flat_to_branches(a: int):
    return a // 6, (a // 3) % 2, a % 3


def branches_to_flat(move: int, crouch: int, attack: int) -> int:
    return move * 6 + crouch * 3 + attack


def flat_mask_from_branch_mask(mask: np.ndarray) -> np.ndarray:
    """18 joint actions: valid when each branch's choice is valid."""
    m, c, a = mask[0:3], mask[3:5], mask[5:8]
    return (m[:, None, None] & c[None, :, None] & a[None, None, :]).reshape(-1)


class AgentController:
    """NeuralOpponent.GetCommand: turns the held decision into a command every tick."""

    def __init__(self, move_set: str = "three"):
        self.move_set = move_set
        self.profile = OpponentProfile()
        self.clear(None)

    def clear(self, me: Optional[Fighter]) -> None:
        self.move_choice = MOVE_STAY
        self.crouch_choice = False
        self.attack_choice = ATTACK_NONE
        self.serial_at_decision = me.attack_serial if me is not None else 0

    def set_action(self, me: Fighter, move: int, crouch: int, attack: int) -> None:
        self.move_choice = int(move)
        self.crouch_choice = int(crouch) == 1
        self.attack_choice = int(attack)
        if self.attack_choice == ATTACK_FOLLOW_UP and self.move_set != "three":
            self.attack_choice = ATTACK_NONE
        self.serial_at_decision = me.attack_serial

    def get_command(self, me: Fighter) -> Command:
        opp = me.opponent
        cmd = Command()
        self.profile.tick(me, opp)
        dx = opp.x - me.x
        toward = 1.0 if dx > 0 else -1.0 if dx < 0 else (1.0 if me.facing_right else -1.0)
        cmd.move_x = toward if self.move_choice == MOVE_FORWARD else -toward if self.move_choice == MOVE_BACK else 0.0
        cmd.crouch = self.crouch_choice
        if me.attack_serial == self.serial_at_decision:   # the press is held until the attack comes out
            if self.attack_choice == ATTACK_PRESS:
                cmd.attack = 0
                if self.move_set == "one":
                    cmd.crouch = False
            elif self.attack_choice == ATTACK_FOLLOW_UP:
                cmd.follow_up = True
        return cmd


class PolicyController(AgentController):
    """A network playing a fighter like the agent does. `policy.act_one(obs, branch_mask, rng) -> (move, crouch,
    attack)`; the env calls decide() at every decision step."""

    def __init__(self, policy, move_set: str = "three"):
        super().__init__(move_set)
        self.policy = policy

    def decide(self, me: Fighter, obs: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> None:
        move, crouch, attack = self.policy.act_one(obs, mask, rng)
        if attack == ATTACK_FOLLOW_UP and not mask[5 + ATTACK_FOLLOW_UP]:
            attack = ATTACK_NONE
        self.set_action(me, move, crouch, attack)


class EpisodeStats:
    """What happened in one episode, from the agent's side (for logs and evaluation)."""
    KEYS = ("damage_dealt", "damage_taken", "hits", "counter_hits", "punish_counters", "attacks_blocked",
            "hits_taken", "blocks", "knockdowns", "knocked_down", "attacks_started", "attacks_connected",
            "low_attacks", "follow_ups", "fu_chances_hit", "fu_used_hit", "fu_chances_block", "fu_used_block",
            "rounds_won", "rounds_lost", "rounds_drawn", "ko_wins", "time_wins", "time_draws", "double_kos",
            "ticks", "decisions")

    def __init__(self) -> None:
        for k in self.KEYS:
            setattr(self, k, 0)

    def as_dict(self) -> Dict[str, float]:
        return {k: getattr(self, k) for k in self.KEYS}


class FightingEnv(gym.Env):
    metadata = {"render_modes": ["ansi"], "render_fps": 15}

    def __init__(self, opponent: str = "curriculum", decision_period: int = 4, round_seconds: float = 100.0,
                 episode: str = "round", move_set: str = "three", observe_profile: bool = True,
                 reset_profile_each_round: bool = True, damage_dealt_reward: float = 1.0,
                 damage_taken_penalty: float = 1.0, unblocked_hit_penalty: float = 1.5,
                 win_reward: float = 1.0, loss_penalty: float = 1.0,
                 knockdown_bonus: float = 0.0, timeout_draw_reward: float = -0.5, double_ko_reward: float = 0.0,
                 agent_side: str = "p1", curriculum_stage: int = 0,
                 earlier_stage_chance: float = 0.1, curriculum_round_seconds=CURRICULUM_ROUND_SECONDS,
                 random_start: float = 0.0, self_play_share: float = 0.7, self_play_latest_share: float = 0.5,
                 opponent_policy=None, dummy_counter_chance: float = 0.5, dummy_counter_follow_up_chance: float = 1.0,
                 hard_stage: bool = True, render_mode: Optional[str] = None):
        super().__init__()
        if opponent not in OPPONENTS:
            raise ValueError(f"opponent must be one of {OPPONENTS}, got {opponent!r}")
        assert episode in ("round", "match") and move_set in ("one", "three") and agent_side in ("p1", "p2", "random")
        self.opponent_spec = opponent
        self.decision_period = int(decision_period)
        self.base_round_seconds = float(round_seconds)
        self.episode_mode = episode
        self.move_set = move_set
        self.observe_profile = observe_profile
        self.reset_profile_each_round = reset_profile_each_round
        # unblocked: extra factor on the damage-taken penalty for hits the agent did not block
        self.rw = dict(dealt=damage_dealt_reward, taken=damage_taken_penalty, unblocked=unblocked_hit_penalty,
                       win=win_reward, loss=loss_penalty,
                       knockdown=knockdown_bonus, time_draw=timeout_draw_reward, double_ko=double_ko_reward)
        self.agent_side = agent_side
        self.curriculum_stage = int(curriculum_stage)
        self.earlier_stage_chance = earlier_stage_chance
        self.curriculum_round_seconds = tuple(curriculum_round_seconds)
        # Chance that a round starts from random positions instead of the spawn points (training only: it shows the
        # agent close-range and corner situations early, without changing the reward)
        self.random_start = float(random_start)
        # Self-play: the snapshot pool (newest last), how often a self-play-stage round is self-play, how often the newest
        self.self_play_pool: List[Any] = []
        self.self_play_share = float(self_play_share)
        self.self_play_latest_share = float(self_play_latest_share)
        self.hard_stage = bool(hard_stage)
        self.self_play_stage = SELF_PLAY_STAGE if self.hard_stage else SELF_PLAY_STAGE - 1
        self.opponent_policy = opponent_policy
        self.dummy_counter = (float(dummy_counter_chance), float(dummy_counter_follow_up_chance))
        if opponent == "policy" and opponent_policy is None:
            raise ValueError('opponent="policy" needs opponent_policy')
        self.render_mode = render_mode

        self.observation_space = spaces.Box(-1.0, 1.0, shape=(OBS_SIZE,), dtype=np.float32)
        self.action_space = spaces.MultiDiscrete(np.array(BRANCHES))

        self.match = Match.create(default_character(), round_seconds=self.base_round_seconds)
        self.match.configure_for_agent_training()
        self.match.hit_applied.append(self._on_hit)
        self.match.round_ended.append(self._on_round_ended)
        for f in self.match.fighters:
            f.hit_received.append(self._make_hit_received(f))
        self.agent_ctrl = AgentController(move_set)
        self.agent_override = None          # a controller that plays the agent's side instead (baselines)
        self.me: Fighter = self.match.fighters[0]
        self.opp: Fighter = self.match.fighters[1]
        self._opponents: Dict[str, Any] = {}
        self.opponent_name = ""
        self.opponent_id = ""               # which snapshot (self-play rounds)
        self.stats = EpisodeStats()
        self._step_reward = 0.0
        self._round_winner: Optional[int] = None
        self._steps = 0

    # ------------------------------------------------------------------ configuration (also via VectorEnv.call)
    def set_curriculum(self, stage: int, round_seconds: Optional[float] = None) -> None:
        self.curriculum_stage = int(stage)
        if round_seconds is not None:
            self.curriculum_round_seconds = tuple(
                round_seconds if i == stage else s for i, s in enumerate(self.curriculum_round_seconds))

    def set_agent_override(self, controller) -> None:
        self.agent_override = controller

    def set_self_play_pool(self, pool: List[Any], latest_share: Optional[float] = None) -> None:
        """Frozen policies (oldest first). Takes effect from the next round."""
        self.self_play_pool = list(pool)
        if latest_share is not None:
            self.self_play_latest_share = float(latest_share)

    # ------------------------------------------------------------------ opponents
    def _seed_int(self) -> int:
        return int(self.np_random.integers(0, 2**31 - 1))

    def _opponent(self, name: str):
        c = self._opponents.get(name)
        if c is None:
            seed = self._seed_int()
            c = {
                "dummy_idle": lambda: TrainingDummy(DUMMY_IDLE, seed),
                "dummy_block": lambda: TrainingDummy(DUMMY_BLOCK, seed, *self.dummy_counter),
                "dummy_attack": lambda: TrainingDummy(DUMMY_ATTACK, seed),
                "cpu": lambda: ScriptedCPU(seed=seed),
                "cpu_random": lambda: ScriptedCPU(seed=seed, randomize_each_round=True),
                "cpu_random_fast": lambda: ScriptedCPU(seed=seed, randomize_each_round=True,
                                                       ranges=FAST_PERSONALITY_RANGES),
                "cpu_punisher": lambda: PunisherCPU(seed),
                "random": lambda: RandomController(seed),
            }[name]()
            self._opponents[name] = c
        return c

    def _scripted_for_stage(self, stage: int) -> str:
        if stage == STAGE_IDLE:
            return "dummy_idle"
        if stage == STAGE_ATTACK_DUMMY:
            return "dummy_attack"
        if stage == STAGE_BLOCK_DUMMY:
            return "dummy_block"
        if stage == STAGE_HARD and self.hard_stage:
            names = list(HARD_LESSON)
            return names[int(self.np_random.choice(len(names), p=list(HARD_LESSON.values())))]
        return "cpu_random"   # STAGE_CPU

    def _self_play_controller(self):
        """A snapshot from the pool: the newest with self_play_latest_share, otherwise an older one (uniform)."""
        pool = self.self_play_pool
        if not pool:
            return None, ""
        if len(pool) == 1 or self.np_random.random() < self.self_play_latest_share:
            snap, name = pool[-1], "self_latest"
        else:
            snap, name = pool[int(self.np_random.integers(0, len(pool) - 1))], "self_past"
        self.opponent_id = str(getattr(snap, "name", ""))
        return PolicyController(snap, self.move_set), name

    def _choose_opponent(self) -> None:
        """At every round start: pick this round's opponent (curriculum)."""
        seconds = self.base_round_seconds
        ctrl, name = None, ""
        self.opponent_id = ""
        if self.opponent_spec == "curriculum":
            stage = max(0, min(self.self_play_stage, self.curriculum_stage))
            seconds = self.curriculum_round_seconds[min(stage, len(self.curriculum_round_seconds) - 1)]
            if stage == self.self_play_stage:
                if self.np_random.random() < self.self_play_share:
                    ctrl, name = self._self_play_controller()
                if ctrl is None:
                    weights = SCRIPTED_STAGE_WEIGHTS if self.hard_stage else SCRIPTED_STAGE_WEIGHTS_NO_HARD
                    lesson = int(self.np_random.choice(len(weights), p=weights))
                    name = self._scripted_for_stage(lesson)
            else:
                if stage > 0 and self.np_random.random() < self.earlier_stage_chance:
                    stage = int(self.np_random.integers(0, stage))
                name = self._scripted_for_stage(stage)
        elif self.opponent_spec == "self_play":
            ctrl, name = self._self_play_controller()
            if ctrl is None:
                name = "cpu_random"
        elif self.opponent_spec == "policy":
            ctrl = PolicyController(self.opponent_policy, self.move_set)
            name = "policy:" + str(getattr(self.opponent_policy, "name", "?"))
        else:
            name = self.opponent_spec
        if ctrl is None:
            ctrl = self._opponent(name)
            if hasattr(ctrl, "reset"):
                ctrl.reset()
        self.opp.controller = ctrl
        self.opponent_name = name
        self.match.round_seconds = seconds

    # ------------------------------------------------------------------ events
    def _make_hit_received(self, f: Fighter):
        def cb(hit_type: int, atk) -> None:
            oc = self._policy_opponent()
            if f is self.opp:
                self.agent_ctrl.profile.on_we_hit_them(hit_type, self.opp)
                if oc is not None:
                    oc.profile.on_they_hit_us()
            else:
                self.agent_ctrl.profile.on_they_hit_us()
                if oc is not None:
                    oc.profile.on_we_hit_them(hit_type, self.me)
        return cb

    def _on_hit(self, h, hit_type: int, damage: int) -> None:
        s = self.stats
        if h.attacker is self.me:
            self._step_reward += self.rw["dealt"] * damage / self.opp.health.max
            s.damage_dealt += damage
            s.attacks_connected += 1
            if hit_type == BLOCKED:
                s.attacks_blocked += 1
            else:
                s.hits += 1
                s.counter_hits += hit_type == COUNTER
                s.punish_counters += hit_type == PUNISH_COUNTER
                if self.opp.is_knocked_down:
                    s.knockdowns += 1
                    self._step_reward += self.rw["knockdown"]
        elif h.target is self.me:
            taken = self.rw["taken"] * damage / self.me.health.max
            if hit_type != BLOCKED:      # unblocked hits cost extra (blocked chip damage keeps the plain penalty)
                taken *= self.rw["unblocked"]
            self._step_reward -= taken
            s.damage_taken += damage
            if hit_type == BLOCKED:
                s.blocks += 1
            else:
                s.hits_taken += 1
                s.knocked_down += self.me.is_knocked_down

    def _on_round_ended(self, winner: int) -> None:
        self._round_winner = winner

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if seed is not None:
            self._opponents.clear()
        side = self.agent_side
        if side == "random":
            side = "p1" if self.np_random.random() < 0.5 else "p2"
        a, b = self.match.fighters
        self.me, self.opp = (a, b) if side == "p1" else (b, a)
        self.me.controller = self.agent_override if self.agent_override is not None else self.agent_ctrl
        self.stats = EpisodeStats()
        self._steps = 0
        self.agent_ctrl.profile.reset(self.opp)
        self._start_round(new_match=True)
        return self._observe(), self._info()

    def _start_round(self, new_match: bool) -> None:
        self._choose_opponent()
        if self.agent_override is not None and hasattr(self.agent_override, "reset"):
            self.agent_override.reset()     # a scripted controller on the agent's side: round start, too
        if new_match:
            self.match.start_match()
        else:
            self.match.round_number += 1
            self.match.start_round()
        if self.random_start > 0 and self.np_random.random() < self.random_start:
            self._random_positions()
        if self.reset_profile_each_round:
            self.agent_ctrl.profile.reset(self.opp)
        self.agent_ctrl.clear(self.me)
        oc = self._policy_opponent()
        if oc is not None:
            oc.profile.reset(self.me)
            oc.clear(self.opp)
        self._round_winner = None

    def _policy_opponent(self) -> Optional[PolicyController]:
        c = self.opp.controller
        return c if isinstance(c, PolicyController) else None

    def _random_positions(self) -> None:
        a, b = self.match.fighters
        lo, hi = a.min_x, a.max_x
        gap = float(self.np_random.uniform(2 * a.half_width + 0.01, min(1.2, hi - lo)))
        left = float(self.np_random.uniform(lo, hi - gap))
        if self.np_random.random() < 0.5:     # P1 on the left (normal) or swapped sides
            xa, xb = left, left + gap
        else:
            xa, xb = left + gap, left
        for f, x in ((a, xa), (b, xb)):
            f.x = f.planned_x = f.last_x = x
        a.facing_right, b.facing_right = xa < xb, xb < xa

    def step(self, action):
        move, crouch, attack = (int(v) for v in np.asarray(action).reshape(-1)[:3])
        if attack == ATTACK_FOLLOW_UP and not self._follow_up_ok():
            attack = ATTACK_NONE        # masked action: treat as "no attack"
        self.agent_ctrl.set_action(self.me, move, crouch, attack)
        oc = self._policy_opponent()
        if oc is not None:   # the network opponent decides on the same tick, from its own side
            oc.decide(self.opp, self._observe_for(self.opp, self.me, oc.profile),
                      self._branch_mask(self.opp), self.np_random)
        self._step_reward = 0.0
        self._steps += 1
        self.stats.decisions += 1

        for _ in range(self.decision_period):
            self._tick()
            if self._round_winner is not None:
                break

        reward = self._step_reward
        terminated = False
        if self._round_winner is not None:
            reward += self._round_result(self._round_winner)
            if self.episode_mode == "round" or self.match.match_decided:
                terminated = True
            else:
                self._start_round(new_match=False)
        truncated = not terminated and self._steps >= self._max_steps()
        info = self._info()
        if terminated or truncated:
            info["episode_stats"] = self._final_stats(truncated)
        return self._observe(), float(reward), terminated, truncated, info

    def _max_steps(self) -> int:
        rounds = 1 if self.episode_mode == "round" else 2 * self.match.rounds_to_win - 1
        return rounds * (self.match.round_ticks // self.decision_period + 2) + 10

    def _round_result(self, winner: int) -> float:
        me = self.match.fighters.index(self.me)
        s = self.stats
        if winner == -1:
            s.rounds_drawn += 1
            if self.match.last_round_reason == "TIME":   # both alive with the same health
                s.time_draws += 1
                return self.rw["time_draw"]
            s.double_kos += 1
            return self.rw["double_ko"]
        if winner == me:
            s.rounds_won += 1
            if self.match.last_round_reason == "TIME":
                s.time_wins += 1
            else:
                s.ko_wins += 1
            return self.rw["win"]
        s.rounds_lost += 1
        return -self.rw["loss"]

    def _tick(self) -> None:
        me = self.me
        serial = me.attack_serial
        fu_before = me.follow_up_available
        self.match.step()
        s = self.stats
        s.ticks += 1
        if me.attack_serial != serial:
            s.attacks_started += 1
            if me.is_follow_up:
                s.follow_ups += 1
                if self._fu_from_block:
                    s.fu_used_block += 1
                else:
                    s.fu_used_hit += 1
            elif me.is_crouching:
                s.low_attacks += 1
        if me.follow_up_available and not fu_before:
            self._fu_from_block = me.follow_up_after_block_open
            if self._fu_from_block:
                s.fu_chances_block += 1
            else:
                s.fu_chances_hit += 1

    _fu_from_block = False

    def _final_stats(self, truncated: bool) -> Dict[str, Any]:
        d = self.stats.as_dict()
        me = self.match.fighters.index(self.me)
        d.update(opponent=self.opponent_name, opponent_id=self.opponent_id, truncated=bool(truncated),
                 round_winner=(-2 if self._round_winner is None else
                               (-1 if self._round_winner == -1 else int(self._round_winner == me))),
                 match_winner=(-2 if not self.match.match_decided else
                               (-1 if self.match._match_winner() == -1 else int(self.match._match_winner() == me))),
                 wins=self.match.wins[me], losses=self.match.wins[1 - me], side=me,
                 health=self.me.health.current, opp_health=self.opp.health.current)
        return d

    def _follow_up_ok(self) -> bool:
        return self.move_set == "three" and self.me.follow_up_available

    def _branch_mask(self, f: Fighter) -> np.ndarray:
        m = np.ones(sum(BRANCHES), dtype=bool)
        m[5 + ATTACK_FOLLOW_UP] = self.move_set == "three" and f.follow_up_available
        return m

    def action_mask(self) -> np.ndarray:
        return self._branch_mask(self.me)

    def _info(self) -> Dict[str, Any]:
        mask = self.action_mask()
        return {"action_mask": mask, "flat_action_mask": flat_mask_from_branch_mask(mask)}

    # ------------------------------------------------------------------ observations (FighterObservations.Collect)
    def _observe(self) -> np.ndarray:
        return self._observe_for(self.me, self.opp, self.agent_ctrl.profile)

    def _observe_for(self, me: Fighter, opp: Fighter, profile: OpponentProfile) -> np.ndarray:
        m = self.match
        o: List[float] = []
        dx = opp.x - me.x
        toward = 1.0 if dx > 0 else -1.0 if dx < 0 else (1.0 if me.facing_right else -1.0)
        min_x, max_x = me.min_x, me.max_x
        width = max_x - min_x

        rt = m.round_ticks
        o += [m.timer_ticks_left / rt if rt > 0 else 0.0,
              me.health.current / me.health.max, opp.health.current / opp.health.max]#timer, my health, opp health
        o.append(min(1.0, abs(dx) / width)) #fighter's distance
        o.append(min(1.0, max(0.0, _wall_behind(me.x, toward, min_x, max_x) / width)))#distance behind me
        o.append(min(1.0, max(0.0, _wall_behind(opp.x, -toward, min_x, max_x) / width)))#distance behind opponent
        o.append(float(me.attack_would_reach(0)))#my light reaches?
        o.append(float(me.attack_would_reach(0, True)))#my low light reaches?

        _add_fighter(o, me, toward)#my fighter stats
        _add_fighter(o, opp, -toward)#my opp stats

        window = max(1, me.data.follow_up_window_ticks)
        o.append(float(me.follow_up_available and self.move_set == "three"))#Is my follow-up available on-hit?
        o.append(float(me.follow_up_after_block_open))#Is my follow-up available on-block?
        o.append(me.follow_up_ticks / window)#ticks left for follow-up
        o.append(float(opp.follow_up_available))#is my opponent able to follow-up?

        o += profile.values(self.observe_profile)#my opponent's decision statistic
        return np.asarray(o, dtype=np.float32)

    def render(self):
        if self.render_mode != "ansi":
            return None
        a, b = self.match.fighters
        return (f"t={self.match.timer_ticks_left:4d} P1 x={a.x:+.3f} hp={a.health.current:3d} "
                f"{'ATK' if a.is_attacking else '   '} | P2 x={b.x:+.3f} hp={b.health.current:3d} "
                f"{'ATK' if b.is_attacking else '   '} vs {self.opponent_name}")


def _wall_behind(x: float, forward: float, min_x: float, max_x: float) -> float:
    return x - min_x if forward > 0 else max_x - x


def _add_fighter(o: List[float], f: Fighter, forward: float) -> None:
    o.append(float(f.can_act))
    o.append(float(f.crouching))
    o.append(float(f.is_hitstun))
    o.append(float(f.is_blockstun))
    o.append(float(f.is_knocked_down))
    o.append(min(1.0, f.stun_ticks_left / 60.0))
    phase = f.attack_phase
    o.append(float(phase == STARTUP))
    o.append(float(phase == ACTIVE))
    o.append(float(phase == RECOVERY))
    attacking = f.is_attacking
    o.append(float(attacking and not f.is_follow_up and not f.crouching))
    o.append(float(attacking and not f.is_follow_up and f.crouching))
    o.append(float(attacking and f.is_follow_up))
    o.append(min(1.0, f.recovery_ticks_left / 40.0))
    vx = f.move_dir_relative * (1.0 if f.facing_right else -1.0)
    o.append(max(-1.0, min(1.0, vx * forward)))


class FlatActionWrapper(gym.ActionWrapper):
    """Discrete(18) joint actions for value-based methods (DQN). Use info["flat_action_mask"]."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.action_space = spaces.Discrete(N_FLAT)

    def action(self, action):
        return np.array(flat_to_branches(int(action)), dtype=np.int64)


def make_env(flat_actions: bool = False, **kwargs) -> gym.Env:
    env: gym.Env = FightingEnv(**kwargs)
    if flat_actions:
        env = FlatActionWrapper(env)
    return env

