"""Self-play: frozen copies of a network that play the opponent's fighter, and the snapshot pool the trainers keep.

A FrozenPolicy is a plain-numpy copy of the network (no torch, picklable, fast for one observation at a time), so the
envs can run it inside env.step() for the opponent's side. It acts like the trained agent does:
  PPO  samples each branch (move / crouch / attack) from the actor's logits, the follow-up masked when unavailable
  DQN  takes the joint action with the highest Q value (with probability `epsilon` a random one)

Self-play schedule (the last curriculum stage: 4, or 3 without the hard stage; see fightenv.env): when the agent
reaches the stage the pool gets its first snapshot, then a new one every `snapshot_interval` steps (the oldest is
dropped past `max_size`). Each self-play round the opponent is the newest snapshot (latest_share of the rounds) or a
random older one, which keeps the agent from only learning to beat its latest self (fictitious self-play). The rest
of the self-play-stage rounds use the scripted opponents, so it does not forget them.
A snapshot is always the agent's own network: an agent never plays another trained agent (PPO vs DQN, earlier runs).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from fightenv import BRANCHES, N_FLAT, flat_to_branches


class FrozenPolicy:
    def __init__(self, kind: str, layers: Sequence[Tuple[np.ndarray, np.ndarray]], activation: str, name: str,
                 step: int = 0, epsilon: float = 0.0, sample: bool = True):
        assert kind in ("ppo", "dqn") and activation in ("tanh", "relu")
        self.kind = kind
        self.layers = [(np.asarray(w, dtype=np.float32), np.asarray(b, dtype=np.float32)) for w, b in layers]
        self.activation = activation
        self.name = name
        self.step = step
        self.epsilon = epsilon      # DQN: random joint action with this probability
        self.sample = sample        # PPO: sample the policy (True) or take the most likely choice

    # ------------------------------------------------------------------ forward pass
    def forward(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        last = len(self.layers) - 1
        for i, (w, b) in enumerate(self.layers):
            x = x @ w.T + b
            if i < last:
                x = np.tanh(x) if self.activation == "tanh" else np.maximum(x, 0.0)
        return x

    def act_one(self, obs: np.ndarray, branch_mask: np.ndarray, rng: np.random.Generator) -> Tuple[int, int, int]:
        y = self.forward(obs)
        if self.kind == "dqn":
            a = int(rng.integers(0, N_FLAT)) if self.epsilon > 0 and rng.random() < self.epsilon else int(np.argmax(y))
            return flat_to_branches(a)
        out, o = [], 0
        for n in BRANCHES:
            logits = y[o:o + n].astype(np.float64)
            m = branch_mask[o:o + n]
            logits = np.where(m, logits, -np.inf)
            if self.sample:
                p = np.exp(logits - logits.max())
                p /= p.sum()
                out.append(int(rng.choice(n, p=p)))
            else:
                out.append(int(np.argmax(logits)))
            o += n
        return out[0], out[1], out[2]

    # evaluation.py interface (when a frozen policy is the one being evaluated)
    eval_deterministic = False

    def act(self, obs: np.ndarray, masks: np.ndarray, deterministic: bool = False) -> np.ndarray:
        rng = self._rng = getattr(self, "_rng", np.random.default_rng(0))
        return np.array([self.act_one(o, m, rng) for o, m in zip(obs, masks)], dtype=np.int64)


def freeze(policy, name: str, step: int = 0, epsilon: Optional[float] = None, sample: bool = True) -> FrozenPolicy:
    """A numpy copy of a PPOPolicy (actor) or DQNPolicy (Q network)."""
    if policy.algo == "ppo":
        seq, act, eps = policy.agent.actor, "tanh", 0.0
    else:
        seq, act = policy.q_network.network, "relu"
        eps = 0.0 if epsilon is None else epsilon
    layers = [(m.weight.detach().cpu().numpy().copy(), m.bias.detach().cpu().numpy().copy())
              for m in seq if hasattr(m, "weight")]
    return FrozenPolicy(policy.algo, layers, act, name, step, eps, sample)


class SelfPlayPool:
    """The snapshots the self-play opponent is drawn from. The trainers call update() regularly."""

    def __init__(self, snapshot_interval: int = 50_000, max_size: int = 10, latest_share: float = 0.5,
                 dqn_epsilon: float = 0.05, start_stage: int = 4):
        self.snapshot_interval = snapshot_interval
        self.max_size = max_size
        self.latest_share = latest_share
        self.dqn_epsilon = dqn_epsilon
        self.start_stage = start_stage
        self.snapshots: List[FrozenPolicy] = []
        self.last_snapshot_step: Optional[int] = None
        self.total_added = 0

    def update(self, policy, envs, step: int, stage: int, run=None) -> bool:
        """Adds a snapshot when self-play is on and one is due; pushes the pool to the envs. True if it added one."""
        if stage < self.start_stage:
            return False
        if self.last_snapshot_step is not None and step - self.last_snapshot_step < self.snapshot_interval:
            return False
        self.last_snapshot_step = step
        self.total_added += 1
        self.snapshots.append(freeze(policy, f"{policy.algo}_self@{step}", step, epsilon=self.dqn_epsilon))
        if len(self.snapshots) > self.max_size:
            self.snapshots.pop(0)
        envs.call("set_self_play_pool", self.snapshots, self.latest_share)
        if run is not None:
            run.on_snapshot(self, step)
        return True

    def state(self) -> Dict[str, Any]:
        return {"snapshot_steps": [s.step for s in self.snapshots], "total_added": self.total_added,
                "snapshot_interval": self.snapshot_interval, "max_size": self.max_size,
                "latest_share": self.latest_share}
