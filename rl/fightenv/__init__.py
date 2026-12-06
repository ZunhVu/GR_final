"""Gymnasium environment for the fighting game.

    import fightenv, gymnasium as gym
    env = gym.make("FightingGame-v0", opponent="cpu")          # MultiDiscrete([3, 2, 3])
    env = gym.make("FightingGameFlat-v0", opponent="cpu")      # Discrete(18)
    envs = fightenv.make_vec_env(8, {"opponent": "curriculum"}, seed=1)
"""
from .env import (BRANCHES, N_FLAT, OBS_SIZE, OPPONENTS, SELF_PLAY_STAGE, FightingEnv, FlatActionWrapper,
                  PolicyController, branches_to_flat, flat_mask_from_branch_mask, flat_to_branches, make_env)
from .vector import ENV_ID, FLAT_ENV_ID, finished_episodes, make_single_env, make_vec_env, register_envs

register_envs()
