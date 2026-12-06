"""Gymnasium plumbing for training and evaluation: registered env ids, single envs and vector envs.

    FightingGame-v0       MultiDiscrete([3, 2, 3]) actions (PPO)
    FightingGameFlat-v0   Discrete(18) joint actions (DQN), a = move * 6 + crouch * 3 + attack

Every env is built with gymnasium.make (so gymnasium's passive env checker and order enforcing run) and wrapped in
gymnasium.wrappers.RecordEpisodeStatistics, which puts the episode return and length in info["episode"].

Vector envs use the SAME_STEP autoreset mode: when a sub-env finishes, step() already returns the first observation
of its next episode, and the finished episode's last observation and info are in info["final_obs"] and
info["final_info"] (with the "_final_info" mask). finished_episodes() reads them.
"""
from __future__ import annotations

import functools
from typing import Any, Dict, List, Optional

import gymnasium as gym
import numpy as np
from gymnasium.wrappers import RecordEpisodeStatistics

ENV_ID = "FightingGame-v0"
FLAT_ENV_ID = "FightingGameFlat-v0"


def register_envs() -> None:
    if ENV_ID not in gym.registry:
        gym.register(id=ENV_ID, entry_point="fightenv.env:FightingEnv")
    if FLAT_ENV_ID not in gym.registry:
        gym.register(id=FLAT_ENV_ID, entry_point="fightenv.env:make_env", kwargs={"flat_actions": True})


def make_single_env(env_kwargs: Optional[Dict[str, Any]] = None, flat_actions: bool = False,
                    seed: Optional[int] = None) -> gym.Env:
    """One game env through gymnasium.make, with episode statistics."""
    register_envs()
    env = gym.make(FLAT_ENV_ID if flat_actions else ENV_ID, **(env_kwargs or {}))
    env = RecordEpisodeStatistics(env)
    if seed is not None:
        env.action_space.seed(seed)
    return env


def _thunk(env_kwargs: Dict[str, Any], flat_actions: bool, seed: int) -> gym.Env:
    return make_single_env(env_kwargs, flat_actions, seed)


def make_vec_env(num_envs: int, env_kwargs: Optional[Dict[str, Any]] = None, seed: int = 0,
                 flat_actions: bool = False, async_envs: bool = False) -> gym.vector.VectorEnv:
    """num_envs copies of the game (SAME_STEP autoreset). async_envs runs them in subprocesses."""
    fns = [functools.partial(_thunk, dict(env_kwargs or {}), flat_actions, seed + i) for i in range(num_envs)]
    mode = gym.vector.AutoresetMode.SAME_STEP
    if async_envs and num_envs > 1:
        return gym.vector.AsyncVectorEnv(fns, autoreset_mode=mode, context="spawn")
    return gym.vector.SyncVectorEnv(fns, autoreset_mode=mode)


def _item(v):
    return v.item() if hasattr(v, "item") else v


def finished_episodes(infos: Dict[str, Any], dones: np.ndarray) -> List[Dict[str, Any]]:
    """The episodes that ended in this vector step: one dict per finished sub-env with "env" (its index),
    "return" and "length" (RecordEpisodeStatistics) and the game's own episode_stats (fightenv.env.EpisodeStats,
    opponent, winner, ...)."""
    out: List[Dict[str, Any]] = []
    if not np.any(dones):
        return out
    fi = infos.get("final_info")
    if fi is None:
        return out
    ep = fi.get("episode")
    ep_mask = fi.get("_episode")
    st = fi.get("episode_stats")
    st_mask = fi.get("_episode_stats")
    for i in np.flatnonzero(dones):
        rec: Dict[str, Any] = {"env": int(i)}
        if st is not None and (st_mask is None or st_mask[i]):
            if isinstance(st, dict):          # gymnasium merges dict infos into a dict of per-env arrays
                rec.update({k: _item(v[i]) for k, v in st.items() if not k.startswith("_")})
            else:
                rec.update(st[i])
        if ep is not None and (ep_mask is None or ep_mask[i]):
            rec["return"] = float(ep["r"][i])
            rec["length"] = int(ep["l"][i])
        out.append(rec)
    return out
