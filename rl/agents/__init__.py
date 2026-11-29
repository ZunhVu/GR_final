"""RL algorithms for the fighting game: PPO and DQN adapted from CleanRL (see LICENSE-cleanrl), plus evaluation."""
from pathlib import Path
from typing import Union

import torch

from . import cleanrl_dqn, cleanrl_ppo
from .common import resolve_device

POLICIES = {"ppo": cleanrl_ppo.PPOPolicy, "dqn": cleanrl_dqn.DQNPolicy}
CONFIGS = {"ppo": cleanrl_ppo.Args, "dqn": cleanrl_dqn.Args}
TRAINERS = {"ppo": cleanrl_ppo.train, "dqn": cleanrl_dqn.train}


def load_agent(path: Union[str, Path], device: str = "cpu"):
    """Load a checkpoint written by train.py. Returns (policy, checkpoint dict)."""
    dev = resolve_device(device)
    state = torch.load(path, map_location=dev, weights_only=False)
    policy = POLICIES[state["algo"]].from_state(state["agent"], dev)
    return policy, state
