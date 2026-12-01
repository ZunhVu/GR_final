"""Gymnasium environment for the fighting game. `gymnasium.make("FightingGame-v0", opponent="cpu")` also works."""
import gymnasium as gym

from .env import (BRANCHES, N_FLAT, OBS_SIZE, OPPONENTS, SELF_PLAY_STAGE, FightingEnv, FlatActionWrapper,
                  PolicyController, branches_to_flat,
                  flat_mask_from_branch_mask, flat_to_branches, make_env)

if "FightingGame-v0" not in gym.registry:
    gym.register(id="FightingGame-v0", entry_point="fightenv.env:FightingEnv")
