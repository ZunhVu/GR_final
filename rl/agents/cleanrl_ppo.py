# Adapted from CleanRL's ppo.py: https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo.py
# MIT License, Copyright (c) 2019 CleanRL developers (see LICENSE-cleanrl in this folder).
# Docs and benchmarks of the original: https://docs.cleanrl.dev/rl-algorithms/ppo/#ppopy
#
# The PPO algorithm (rollout, GAE, clipped surrogate, clipped value loss, entropy bonus, advantage normalisation,
# learning-rate annealing, gradient clipping, target-KL early stop, logged metrics) is CleanRL's, unchanged.
# Changes, each marked "MODIFIED" below:
#   1. MultiDiscrete actions with invalid action masking: one categorical per branch (move / crouch / attack), with
#      CleanRL's CategoricalMasked from its gym-microrts PPO (Huang & Ontanon 2022, "A Closer Look at Invalid Action
#      Masking in Policy Gradient Algorithms"). The masks are stored in the rollout and reused in the update.
#   2. Environment: the fighting game (fightenv) in a gymnasium 1.x SyncVectorEnv with SAME_STEP autoreset (the
#      gym 0.26 behaviour the original was written for), built with gymnasium.make("FightingGame-v0") and wrapped in
#      RecordEpisodeStatistics (fightenv/vector.py). The game's own episode statistics come from the env's info.
#   3. Project hooks through `run` (train.py): curriculum, extra TensorBoard scalars, evaluation, checkpoints.
#      Arguments come from train.py instead of tyro; wandb, video capture and the HF upload are left out.
#      run.should_stop() ends the loop early for --stop-at-step (hpsearch.py trials).
#   4. Default hyperparameters for this game instead of CartPole's: the best trial of the hyperparameter search
#      (hpsearch.py, 8 Dec 2026, run ppo_v2_tuned), hidden size 512 instead of 64. The previous defaults (used by
#      ppo_v2_hard): lr 3e-4, num_steps 1280, update_epochs 3, ent_coef 5e-3, gamma 0.99, gae_lambda 0.95,
#      clip_coef 0.2, hidden_size 256.
#   5. Self-play (agents/selfplay.py): from the last curriculum stage (4, or 3 with --no-hard-stage) the envs'
#      opponent is often a frozen snapshot of this agent; run.self_play adds snapshots between iterations.
#      The PPO update itself only sees the learner's side.
from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.categorical import Categorical

from fightenv import BRANCHES, OBS_SIZE

from .common import EpisodeMonitor, Timer, apply_curriculum, finished_episodes, make_vec_env


@dataclass
class Args:
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""

    # Algorithm specific arguments
    total_timesteps: int = 2_000_000
    """total timesteps of the experiments"""
    learning_rate: float = 6.73e-4
    """the learning rate of the optimizer"""
    num_envs: int = 8
    """the number of parallel game environments"""
    num_steps: int = 640
    """the number of steps to run in each environment per policy rollout (8 x 640 = 5,120 steps per update)"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""
    gamma: float = 0.98
    """the discount factor gamma"""
    gae_lambda: float = 0.9
    """the lambda for the general advantage estimation"""
    num_minibatches: int = 20
    """the number of mini-batches (5,120 / 20 = minibatches of 256)"""
    update_epochs: int = 4
    """the K epochs to update the policy"""
    norm_adv: bool = True
    """Toggles advantages normalization"""
    clip_coef: float = 0.3
    """the surrogate clipping coefficient"""
    clip_vloss: bool = True
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    ent_coef: float = 6.48e-3
    """coefficient of the entropy"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    target_kl: Optional[float] = None
    """the target KL divergence threshold"""
    hidden_size: int = 512
    """MODIFIED: width of the two hidden layers (64 in the original)"""

    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


# MODIFIED: CategoricalMasked, as in CleanRL's gym-microrts PPO (invalid action masking)
class CategoricalMasked(Categorical):
    def __init__(self, probs=None, logits=None, validate_args=None, masks=None):
        self.masks = masks
        if masks is None:
            super().__init__(probs, logits, validate_args)
        else:
            self.masks = masks.bool()
            logits = torch.where(self.masks, logits, torch.tensor(-1e8, device=logits.device))
            super().__init__(probs, logits, validate_args)

    def entropy(self):
        if self.masks is None:
            return super().entropy()
        p_log_p = self.logits * self.probs
        p_log_p = torch.where(self.masks, p_log_p, torch.tensor(0.0, device=p_log_p.device))
        return -p_log_p.sum(-1)


class Agent(nn.Module):
    def __init__(self, obs_dim: int = OBS_SIZE, nvec=BRANCHES, hidden: int = 64):
        super().__init__()
        self.nvec = list(nvec)   # MODIFIED: MultiDiscrete branch sizes
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, 1), std=1.0),
        )
        self.actor = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, sum(self.nvec)), std=0.01),   # MODIFIED: one logit per branch choice
        )

    def get_value(self, x):
        return self.critic(x)

    # MODIFIED: MultiDiscrete + invalid action masks (gym-microrts PPO layout: actions are [batch, branches])
    def _dists(self, x, invalid_action_masks=None):
        split_logits = torch.split(self.actor(x), self.nvec, dim=1)
        if invalid_action_masks is None:
            return [Categorical(logits=l) for l in split_logits]
        split_masks = torch.split(invalid_action_masks, self.nvec, dim=1)
        return [CategoricalMasked(logits=l, masks=m) for (l, m) in zip(split_logits, split_masks)]

    def get_action_and_value(self, x, action=None, invalid_action_masks=None):#samples an action, or takes a given one, then return the action, the probability of that action, the entropy and the critic's value
        multi_categoricals = self._dists(x, invalid_action_masks)
        if action is None:#rollout, sample from the policy to decide an action
            action = torch.stack([c.sample() for c in multi_categoricals])
        else:
            action = action.T
        logprob = torch.stack([c.log_prob(a) for a, c in zip(action, multi_categoricals)])
        entropy = torch.stack([c.entropy() for c in multi_categoricals])
        return action.T, logprob.sum(0), entropy.sum(0), self.critic(x)

    def get_greedy_action(self, x, invalid_action_masks=None):
        """MODIFIED (evaluation only): the most likely valid choice in every branch."""
        return torch.stack([c.logits.argmax(-1) for c in self._dists(x, invalid_action_masks)], dim=1)


class PPOPolicy:
    """What train.py / evaluate.py use: act(), checkpoints."""
    algo = "ppo"
    eval_deterministic = False   # the trained policy is stochastic (mix-ups): evaluation samples it

    def __init__(self, args: Args, device: torch.device):
        self.args = args
        self.device = device
        self.agent = Agent(OBS_SIZE, BRANCHES, args.hidden_size).to(device)

    @torch.no_grad()
    def act(self, obs: np.ndarray, branch_masks: np.ndarray, deterministic: bool = False) -> np.ndarray:
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        m = torch.as_tensor(branch_masks, dtype=torch.bool, device=self.device)
        if deterministic:
            return self.agent.get_greedy_action(x, m).cpu().numpy()
        action, _, _, _ = self.agent.get_action_and_value(x, invalid_action_masks=m)
        return action.cpu().numpy()

    def state_dict(self) -> Dict[str, Any]:
        return {"algo": self.algo, "config": asdict(self.args), "agent": self.agent.state_dict()}

    @classmethod
    def from_state(cls, state: Dict[str, Any], device: torch.device) -> "PPOPolicy":
        p = cls(Args(**state["config"]), device)
        p.agent.load_state_dict(state["agent"])
        return p


def train(args: Args, env_kwargs: Dict[str, Any], run, seed: int = 1) -> PPOPolicy:
    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    args.num_iterations = args.total_timesteps // args.batch_size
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

    # env setup (MODIFIED: the fighting game, SAME_STEP autoreset)
    envs = make_vec_env(args.num_envs, env_kwargs, seed=seed, async_envs=run.async_envs)   # MODIFIED
    single_obs_shape = envs.single_observation_space.shape
    mask_size = int(sum(BRANCHES))

    policy = PPOPolicy(args, device)
    agent = policy.agent
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    # MODIFIED: project hooks
    monitor = EpisodeMonitor()
    cur = run.curriculum
    apply_curriculum(envs, cur)
    timer = Timer()

    # ALGO Logic: Storage setup
    obs = torch.zeros((args.num_steps, args.num_envs) + single_obs_shape).to(device)
    actions = torch.zeros((args.num_steps, args.num_envs, len(BRANCHES))).to(device)
    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    values = torch.zeros((args.num_steps, args.num_envs)).to(device)
    invalid_action_masks = torch.zeros((args.num_steps, args.num_envs, mask_size), dtype=torch.bool).to(device)  # MODIFIED

    # TRY NOT TO MODIFY: start the game
    global_step = 0
    start_time = time.time()
    next_obs, infos = envs.reset(seed=seed)
    next_obs = torch.Tensor(next_obs).to(device)
    next_mask = torch.as_tensor(infos["action_mask"], dtype=torch.bool).to(device)   # MODIFIED
    next_done = torch.zeros(args.num_envs).to(device)

    for iteration in range(1, args.num_iterations + 1):
        # Annealing the rate if instructed to do so.
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow

        for step in range(0, args.num_steps):
            global_step += args.num_envs
            obs[step] = next_obs
            dones[step] = next_done
            invalid_action_masks[step] = next_mask   # MODIFIED

            # ALGO LOGIC: action logic
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs, invalid_action_masks=next_mask)
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            # TRY NOT TO MODIFY: execute the game and log data.
            next_obs, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
            next_done = np.logical_or(terminations, truncations)
            rewards[step] = torch.tensor(reward).to(device).view(-1)
            next_mask = torch.as_tensor(infos["action_mask"], dtype=torch.bool).to(device)   # MODIFIED

            # MODIFIED: episodes from RecordEpisodeStatistics (final_info, gymnasium 1.x) + game statistics + curriculum
            for ep in finished_episodes(infos, next_done):
                writer.add_scalar("charts/episodic_return", ep["return"], global_step)
                writer.add_scalar("charts/episodic_length", ep["length"], global_step)
                monitor.add(ep["return"], ep)
                if cur.add(ep["return"]):
                    apply_curriculum(envs, cur)
                    run.on_stage_up(global_step)
                    run.self_play.update(policy, envs, global_step, cur.stage, run)   # MODIFIED: first snapshot

            next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(next_done).to(device)

        # bootstrap value if not done
        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards).to(device)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values

        # flatten the batch
        b_obs = obs.reshape((-1,) + single_obs_shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1, len(BRANCHES)))
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)
        b_invalid_action_masks = invalid_action_masks.reshape((-1, mask_size))   # MODIFIED

        # Optimizing the policy and value network
        b_inds = np.arange(args.batch_size)
        clipfracs = []
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                    b_obs[mb_inds], b_actions.long()[mb_inds], b_invalid_action_masks[mb_inds])   # MODIFIED: masks
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * v_loss_max.mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None and approx_kl > args.target_kl:
                break

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
        writer.add_scalar("losses/clipfrac", np.mean(clipfracs), global_step)
        writer.add_scalar("losses/explained_variance", explained_var, global_step)
        writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

        # MODIFIED: project logging, evaluation and checkpoints
        summary = monitor.write(writer, global_step)
        run.log_progress(global_step, timer, summary, cur, extra={
            "policy_loss": pg_loss.item(), "value_loss": v_loss.item(), "entropy": entropy_loss.item(),
            "approx_kl": approx_kl.item(), "explained_variance": float(explained_var)})
        run.maybe_evaluate(policy, global_step)
        run.maybe_checkpoint(policy, global_step)
        run.self_play.update(policy, envs, global_step, cur.stage, run)   # MODIFIED: self-play snapshots
        if run.should_stop(global_step):   # MODIFIED: --stop-at-step (hyperparameter-search trials)
            break

    envs.close()
    run.final_step = global_step
    return policy
