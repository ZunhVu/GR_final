# Adapted from CleanRL's dqn.py: https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/dqn.py
# MIT License, Copyright (c) 2019 CleanRL developers (see LICENSE-cleanrl in this folder).
# Docs and benchmarks of the original: https://docs.cleanrl.dev/rl-algorithms/dqn/#dqnpy
#
# The DQN algorithm (epsilon-greedy with a linear schedule, replay buffer, one-step TD target from a target network,
# MSE loss, periodic (soft) target update, timeout handling via the real next observation) is CleanRL's, unchanged.
# Changes, each marked "MODIFIED" below:
#   1. Environment: the fighting game with its 18 joint actions (FlatActionWrapper: move x crouch x attack) in a
#      gymnasium 1.x SyncVectorEnv with SAME_STEP autoreset (gymnasium.make("FightingGameFlat-v0") +
#      RecordEpisodeStatistics, fightenv/vector.py); the game's own episode statistics come from the env's info.
#      The follow-up is not masked: when it is unavailable the game treats it as "no attack", so every action is legal.
#   2. A small ReplayBuffer here replaces cleanrl_utils.buffers (the same fields and sampling, no SB3 dependency).
#   3. Project hooks through `run` (train.py): curriculum, extra TensorBoard scalars, evaluation, checkpoints.
#      Arguments come from train.py instead of tyro; wandb, video capture and the HF upload are left out.
#      run.should_stop() ends the loop early for --stop-at-step (hpsearch.py trials).
#   4. Default hyperparameters for this game instead of CartPole's: the best trial of the hyperparameter search
#      (hpsearch.py, 8 Dec 2026, run dqn_v2_tuned). The previous defaults (used by dqn_v2_hard): lr 2.5e-4,
#      buffer 200k, batch 128, target update every 1000 steps, exploration_fraction 0.25, end_e 0.05, train every 4.
#      The hidden layer widths are a setting (hidden_sizes, default CartPole's 120,84).
#   5. Self-play (agents/selfplay.py): from the last curriculum stage (4, or 3 with --no-hard-stage) the env's
#      opponent is often a frozen snapshot of this agent (greedy, epsilon 0.05); run.self_play adds snapshots.
#      The replay buffer only holds the learner's side.
from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from fightenv import N_FLAT, OBS_SIZE, flat_to_branches

from .common import EpisodeMonitor, Timer, apply_curriculum, finished_episodes, make_vec_env


@dataclass
class Args:
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""

    # Algorithm specific arguments
    total_timesteps: int = 2_000_000
    """total timesteps of the experiments"""
    learning_rate: float = 5.11e-5
    """the learning rate of the optimizer"""
    num_envs: int = 1
    """the number of parallel game environments"""
    buffer_size: int = 100_000
    """the replay memory buffer size"""
    gamma: float = 0.99
    """the discount factor gamma"""
    tau: float = 1.0
    """the target network update rate"""
    target_network_frequency: int = 500
    """the timesteps it takes to update the target network"""
    batch_size: int = 256
    """the batch size of sample from the reply memory"""
    start_e: float = 1
    """the starting epsilon for exploration"""
    end_e: float = 0.1
    """the ending epsilon for exploration"""
    exploration_fraction: float = 0.434
    """the fraction of `total-timesteps` it takes from start-e to go end-e"""
    learning_starts: int = 10000
    """timestep to start learning"""
    train_frequency: int = 8
    """the frequency of training"""
    hidden_sizes: str = "120,84"
    """MODIFIED: widths of the Q-network's hidden layers, comma-separated (CleanRL's network is 120,84)"""


# ALGO LOGIC: initialize agent here:
class QNetwork(nn.Module):
    def __init__(self, obs_dim: int = OBS_SIZE, n_actions: int = N_FLAT, hidden_sizes: str = "120,84"):
        super().__init__()
        # MODIFIED: hidden layer widths from Args.hidden_sizes (CleanRL: 120, 84)
        sizes = [obs_dim] + [int(h) for h in str(hidden_sizes).split(",") if h.strip()] #47->120->84->18
        layers = []
        for a, b in zip(sizes[:-1], sizes[1:]):#(47,120),(120,84),(84,18)
            layers += [nn.Linear(a, b), nn.ReLU()]
        self.network = nn.Sequential(*layers, nn.Linear(sizes[-1], n_actions))

    def forward(self, x):
        return self.network(x)


def linear_schedule(start_e: float, end_e: float, duration: int, t: int):
    slope = (end_e - start_e) / duration
    return max(slope * t + start_e, end_e)


class ReplayBufferSamples:
    def __init__(self, observations, actions, next_observations, dones, rewards):
        self.observations = observations
        self.actions = actions
        self.next_observations = next_observations
        self.dones = dones
        self.rewards = rewards


class ReplayBuffer:
    """MODIFIED: stands in for cleanrl_utils.buffers.ReplayBuffer (handle_timeout_termination=False)."""

    def __init__(self, buffer_size: int, obs_dim: int, device: torch.device, n_envs: int = 1):
        self.buffer_size = max(buffer_size // n_envs, 1)
        self.n_envs = n_envs
        self.device = device
        self.observations = np.zeros((self.buffer_size, n_envs, obs_dim), dtype=np.float32)
        self.next_observations = np.zeros((self.buffer_size, n_envs, obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.buffer_size, n_envs, 1), dtype=np.int64)
        self.rewards = np.zeros((self.buffer_size, n_envs), dtype=np.float32)
        self.dones = np.zeros((self.buffer_size, n_envs), dtype=np.float32)
        self.pos = 0
        self.full = False

    def add(self, obs, next_obs, action, reward, done, infos) -> None:
        self.observations[self.pos] = np.array(obs)
        self.next_observations[self.pos] = np.array(next_obs)
        self.actions[self.pos] = np.array(action).reshape((self.n_envs, 1))
        self.rewards[self.pos] = np.array(reward)
        self.dones[self.pos] = np.array(done)
        self.pos += 1
        if self.pos == self.buffer_size:
            self.full = True
            self.pos = 0

    def size(self) -> int:
        return self.buffer_size if self.full else self.pos

    def sample(self, batch_size: int) -> ReplayBufferSamples:
        upper = self.buffer_size if self.full else self.pos
        batch_inds = np.random.randint(0, upper, size=batch_size)
        env_inds = np.random.randint(0, high=self.n_envs, size=(len(batch_inds),))
        t = lambda x: torch.as_tensor(x, device=self.device)   # noqa: E731
        return ReplayBufferSamples(
            t(self.observations[batch_inds, env_inds]),
            t(self.actions[batch_inds, env_inds]),
            t(self.next_observations[batch_inds, env_inds]),
            t(self.dones[batch_inds, env_inds].reshape(-1, 1)),
            t(self.rewards[batch_inds, env_inds].reshape(-1, 1)),
        )


class DQNPolicy:
    """What train.py / evaluate.py use: act(), checkpoints."""
    algo = "dqn"
    eval_deterministic = True   # greedy

    def __init__(self, args: Args, device: torch.device):
        self.args = args
        self.device = device
        self.q_network = QNetwork(hidden_sizes=args.hidden_sizes).to(device)   # MODIFIED: layer widths

    @torch.no_grad()
    def act(self, obs: np.ndarray, branch_masks: np.ndarray, deterministic: bool = True) -> np.ndarray:
        if not deterministic and random.random() < self.args.end_e:
            flat = np.random.randint(0, N_FLAT, size=len(obs))
        else:
            q_values = self.q_network(torch.as_tensor(obs, dtype=torch.float32, device=self.device))
            flat = torch.argmax(q_values, dim=1).cpu().numpy()
        return np.array([flat_to_branches(int(a)) for a in flat], dtype=np.int64)

    def state_dict(self) -> Dict[str, Any]:
        return {"algo": self.algo, "config": asdict(self.args), "q_network": self.q_network.state_dict()}

    @classmethod
    def from_state(cls, state: Dict[str, Any], device: torch.device) -> "DQNPolicy":
        p = cls(Args(**state["config"]), device)
        p.q_network.load_state_dict(state["q_network"])
        return p


def train(args: Args, env_kwargs: Dict[str, Any], run, seed: int = 1) -> DQNPolicy:
    assert args.num_envs == 1, "vectorized envs are not supported at the moment"
    writer = run.writer
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in asdict(args).items()])),
    )

    # TRY NOT TO MODIFY: seeding
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = run.device

    # env setup (MODIFIED: the fighting game, 18 joint actions, SAME_STEP autoreset)
    envs = make_vec_env(args.num_envs, env_kwargs, seed=seed, flat_actions=True)   # MODIFIED

    policy = DQNPolicy(args, device)
    q_network = policy.q_network
    optimizer = optim.Adam(q_network.parameters(), lr=args.learning_rate)
    target_network = QNetwork(hidden_sizes=args.hidden_sizes).to(device)   # MODIFIED: layer widths
    target_network.load_state_dict(q_network.state_dict())

    rb = ReplayBuffer(args.buffer_size, OBS_SIZE, device, args.num_envs)

    # MODIFIED: project hooks
    monitor = EpisodeMonitor()
    cur = run.curriculum
    apply_curriculum(envs, cur)
    timer = Timer()
    last_log = 0
    metrics: Dict[str, float] = {}

    start_time = time.time()

    # TRY NOT TO MODIFY: start the game
    obs, _ = envs.reset(seed=seed)
    for global_step in range(args.total_timesteps):
        # ALGO LOGIC: put action logic here
        epsilon = linear_schedule(args.start_e, args.end_e, args.exploration_fraction * args.total_timesteps, global_step) #max((1-0.9)*t/(0.434*2000000),0.1)
        if random.random() < epsilon:
            actions = np.array([envs.single_action_space.sample() for _ in range(envs.num_envs)])
        else:
            q_values = q_network(torch.Tensor(obs).to(device))#input the current state to the network
            actions = torch.argmax(q_values, dim=1).cpu().numpy() 

        # TRY NOT TO MODIFY: execute the game and log data.
        next_obs, rewards, terminations, truncations, infos = envs.step(actions)

        # MODIFIED: episodes from RecordEpisodeStatistics (final_info, gymnasium 1.x) + game statistics + curriculum
        for ep in finished_episodes(infos, np.logical_or(terminations, truncations)):
            writer.add_scalar("charts/episodic_return", ep["return"], global_step)
            writer.add_scalar("charts/episodic_length", ep["length"], global_step)
            monitor.add(ep["return"], ep)
            if cur.add(ep["return"]):
                apply_curriculum(envs, cur)
                run.on_stage_up(global_step)

        # TRY NOT TO MODIFY: save data to reply buffer; handle `final_observation`
        real_next_obs = next_obs.copy()
        for idx, trunc in enumerate(truncations):
            if trunc:
                real_next_obs[idx] = infos["final_obs"][idx]   # MODIFIED: gymnasium 1.x key name
        rb.add(obs, real_next_obs, actions, rewards, terminations, infos)

        # TRY NOT TO MODIFY: CRUCIAL step easy to overlook
        obs = next_obs

        # ALGO LOGIC: training.
        if global_step > args.learning_starts:
            if global_step % args.train_frequency == 0:
                data = rb.sample(args.batch_size)
                with torch.no_grad():
                    target_max, _ = target_network(data.next_observations).max(dim=1)#input 256 replay sample: 256*47
                    td_target = data.rewards.flatten() + args.gamma * target_max * (1 - data.dones.flatten())
                old_val = q_network(data.observations).gather(1, data.actions).squeeze()
                loss = F.mse_loss(td_target, old_val)#(target value - old value)^2/batchsize

                if global_step % 100 == 0:
                    writer.add_scalar("losses/td_loss", loss, global_step)
                    writer.add_scalar("losses/q_values", old_val.mean().item(), global_step)
                    writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)
                    metrics = {"td_loss": loss.item(), "q_values": old_val.mean().item()}

                # optimize the model
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # update target network
            if global_step % args.target_network_frequency == 0:
                for target_network_param, q_network_param in zip(target_network.parameters(), q_network.parameters()):
                    target_network_param.data.copy_(
                        args.tau * q_network_param.data + (1.0 - args.tau) * target_network_param.data
                    )
                    #w- <- tau.w+(1-tau)*w- 

        # MODIFIED: project logging, evaluation and checkpoints
        step = global_step + 1
        if step - last_log >= run.log_interval:
            last_log = step
            writer.add_scalar("charts/epsilon", epsilon, step)
            summary = monitor.write(writer, step)
            run.log_progress(step, timer, summary, cur, extra={"epsilon": epsilon, **metrics})
        run.maybe_evaluate(policy, step)
        run.maybe_checkpoint(policy, step)
        run.self_play.update(policy, envs, step, cur.stage, run)   # MODIFIED: self-play snapshots
        if run.should_stop(step):   # MODIFIED: --stop-at-step (hyperparameter-search trials)
            break

    envs.close()
    run.final_step = step
    return policy
