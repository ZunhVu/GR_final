"""Shared pieces for the CleanRL trainers: vector envs, episode logging, curriculum, devices."""
from __future__ import annotations

import json
import logging
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import gymnasium as gym
import numpy as np
import torch

from fightenv import make_env

def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


# --------------------------------------------------------------------------------------------- vector envs

def make_vec_env(num_envs: int, env_kwargs: Dict[str, Any], seed: int, async_envs: bool = False,
                 flat_actions: bool = False) -> gym.vector.VectorEnv:
    """N copies of the game. SAME_STEP autoreset: a finished env is reset inside step(), and its last observation
    and episode stats are in info["final_obs"] / info["final_info"]."""
    def thunk(i: int) -> Callable[[], gym.Env]:
        def f() -> gym.Env:
            env = make_env(flat_actions=flat_actions, **env_kwargs)
            env.action_space.seed(seed + i)
            return env
        return f
    fns = [thunk(i) for i in range(num_envs)]
    mode = gym.vector.AutoresetMode.SAME_STEP
    if async_envs and num_envs > 1:
        return gym.vector.AsyncVectorEnv(fns, autoreset_mode=mode, context="spawn")
    return gym.vector.SyncVectorEnv(fns, autoreset_mode=mode)


def finished_episodes(infos: Dict[str, Any], dones: np.ndarray) -> List[Dict[str, Any]]:
    """Episode stats of the envs that finished this step (vector-env info layout)."""
    out = []
    if not np.any(dones):
        return out
    fi = infos.get("final_info")
    if fi is None:
        return out
    stats = fi.get("episode_stats")
    present = fi.get("_episode_stats")
    if stats is None:
        return out
    for i in np.nonzero(dones)[0]:
        if present is None or present[i]:
            if isinstance(stats, dict):   # gymnasium merges dict infos into a dict of per-env arrays
                out.append({k: _scalar(v[i]) for k, v in stats.items() if not k.startswith("_")})
            else:
                out.append(stats[i])
    return out


def _scalar(v):
    return v.item() if hasattr(v, "item") else v


# --------------------------------------------------------------------------------------------- logging

def setup_logger(run_dir: Path, name: str = "fight_rl") -> logging.Logger:
    logger = logging.getLogger(f"{name}.{run_dir.name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(run_dir / "train.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


class EpisodeMonitor:
    """Rolling statistics over finished training episodes, written to TensorBoard under rollout/."""

    def __init__(self, window: int = 100):
        self.window = window
        self.all: deque = deque(maxlen=window)
        self.by_opp: Dict[str, deque] = defaultdict(lambda: deque(maxlen=window))
        self.episodes = 0

    def add(self, ep_return: float, stats: Dict[str, Any]) -> None:
        rec = dict(stats)
        rec["return"] = float(ep_return)
        self.all.append(rec)
        self.by_opp[str(stats.get("opponent", "?"))].append(rec)
        self.episodes += 1

    @staticmethod
    def summarize(recs: Iterable[Dict[str, Any]]) -> Dict[str, float]:
        recs = list(recs)
        if not recs:
            return {}
        n = len(recs)

        def mean(k: str) -> float:
            return float(np.mean([r[k] for r in recs]))

        att = sum(r["attacks_started"] for r in recs)
        conn = sum(r["attacks_connected"] for r in recs)
        fu_h = sum(r["fu_chances_hit"] for r in recs)
        fu_b = sum(r["fu_chances_block"] for r in recs)
        return {
            "ep_return": mean("return"),
            "ep_decisions": mean("decisions"),
            "round_seconds": mean("ticks") / 60.0,
            "win_rate": sum(r["round_winner"] == 1 for r in recs) / n,
            "loss_rate": sum(r["round_winner"] == 0 for r in recs) / n,
            "draw_rate": sum(r["round_winner"] == -1 for r in recs) / n,
            "damage_dealt": mean("damage_dealt"),
            "damage_taken": mean("damage_taken"),
            "attacks_per_round": att / n,
            "whiff_rate": 1.0 - conn / att if att else 0.0,
            "hit_share": sum(r["hits"] for r in recs) / conn if conn else 0.0,
            "blocks_per_round": mean("blocks"),
            "low_attack_share": sum(r["low_attacks"] for r in recs) / att if att else 0.0,
            "follow_up_after_hit": sum(r["fu_used_hit"] for r in recs) / fu_h if fu_h else 0.0,
            "follow_up_after_block": sum(r["fu_used_block"] for r in recs) / fu_b if fu_b else 0.0,
        }

    def write(self, writer, step: int) -> Dict[str, float]:
        s = self.summarize(self.all)
        for k, v in s.items():
            writer.add_scalar(f"rollout/{k}", v, step)
        for opp, recs in self.by_opp.items():
            so = self.summarize(recs)
            for k in ("ep_return", "win_rate", "damage_dealt", "damage_taken"):
                if k in so:
                    writer.add_scalar(f"rollout_by_opponent/{opp}/{k}", so[k], step)
        writer.add_scalar("rollout/episodes", self.episodes, step)
        return s


# --------------------------------------------------------------------------------------------- curriculum

class Curriculum:
    """config/fighter.yaml: the stage goes up once the smoothed episode reward passes the lesson threshold.
    Stages: 0 idle dummy, 1 block/attack dummy, 2 random-style CPU, 3 self-play (+ the scripted opponents)."""

    def __init__(self, thresholds=(1.5, 0.8, 1.0), min_lesson_length=(200, 500, 500),
                 round_seconds=(30.0, 45.0, 100.0, 100.0), window: int = 100, enabled: bool = True):
        self.thresholds = list(thresholds)
        self.min_lesson = list(min_lesson_length)
        self.round_seconds = list(round_seconds)
        self.window = window
        self.enabled = enabled
        self.stage = 0
        self.rewards: deque = deque(maxlen=window)
        self.lesson_episodes = 0

    @property
    def final(self) -> bool:
        return self.stage >= len(self.thresholds)

    def add(self, ep_return: float) -> bool:
        """Returns True when the stage went up."""
        if not self.enabled or self.final:
            return False
        self.rewards.append(ep_return)
        self.lesson_episodes += 1
        if (self.lesson_episodes >= self.min_lesson[self.stage] and len(self.rewards) >= min(self.window, 20)
                and float(np.mean(self.rewards)) >= self.thresholds[self.stage]):
            self.stage += 1
            self.rewards.clear()
            self.lesson_episodes = 0
            return True
        return False

    def smoothed(self) -> float:
        return float(np.mean(self.rewards)) if self.rewards else 0.0

    def state_dict(self) -> Dict[str, Any]:
        return {"stage": self.stage, "lesson_episodes": self.lesson_episodes}

    def load_state_dict(self, d: Dict[str, Any]) -> None:
        self.stage = int(d.get("stage", 0))
        self.lesson_episodes = int(d.get("lesson_episodes", 0))


def apply_curriculum(envs: gym.vector.VectorEnv, cur: Curriculum) -> None:
    stage = min(cur.stage, len(cur.round_seconds) - 1)
    envs.call("set_curriculum", stage, cur.round_seconds[stage])


# --------------------------------------------------------------------------------------------- misc

class Timer:
    def __init__(self) -> None:
        self.t0 = time.time()
        self.last_t = self.t0
        self.last_step = 0

    def sps(self, step: int) -> float:
        now = time.time()
        v = (step - self.last_step) / max(1e-6, now - self.last_t)
        self.last_t, self.last_step = now, step
        return v

    def elapsed(self) -> float:
        return time.time() - self.t0


def save_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")


def _json_default(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)
