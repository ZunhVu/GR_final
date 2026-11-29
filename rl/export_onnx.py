"""Export trained policies to ONNX for the Unity game (NeuralOpponent.cs, Unity Inference Engine).

    python rl/export_onnx.py --checkpoint rl/runs/smoke_cleanrl_ppo/checkpoints/final.pt --name fighter_ppo
    python rl/export_onnx.py --checkpoint rl/runs/smoke_cleanrl_dqn/checkpoints/step_100000.pt --name fighter_dqn

Each export writes:
    Assets/Resources/Models/<name>.onnx      the network (Unity loads it with Resources.Load<ModelAsset>)
    rl/exports/<name>.vectors.json           observations from real games and the network's outputs for them; the
                                             Unity check (Tools > Fighting Game > Check Neural Opponents) compares
                                             Unity's results with these

The network's interface (kept small so the game does the masking and sampling, exactly as the Python env does):
    input  "obs"       float [1, 47]  FighterAgent / fightenv observation
    output "logits"    float [1, 8]   PPO: actor logits, branches move (3) | crouch (2) | attack (3)
    output "q_values"  float [1, 18]  DQN: Q per joint action a = move * 6 + crouch * 3 + attack
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RL_DIR))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from agents import load_agent  # noqa: E402
from agents.evaluation import RandomPolicy  # noqa: E402
from fightenv import OBS_SIZE, FightingEnv  # noqa: E402
from fightsim.data import repo_root  # noqa: E402

OPSET = 15


class PPOExport(nn.Module):
    def __init__(self, actor: nn.Module):
        super().__init__()
        self.actor = actor

    def forward(self, obs):
        return self.actor(obs)


class DQNExport(nn.Module):
    def __init__(self, q: nn.Module):
        super().__init__()
        self.q = q

    def forward(self, obs):
        return self.q(obs)


def sample_observations(policy, n: int, seed: int = 0):
    """Observations (and action masks) from real games: the policy itself and a random player vs the CPUs."""
    obs_list, mask_list = [], []
    rng = np.random.default_rng(seed)
    players = [policy, RandomPolicy(seed)]
    for k, opp in enumerate(("cpu", "cpu_random", "dummy_block", "cpu")):
        env = FightingEnv(opponent=opp, episode="match")
        o, info = env.reset(seed=seed + k)
        player = players[k % 2]
        while len(obs_list) < n * (k + 1) // 4:
            if rng.random() < 0.1:
                obs_list.append(o)
                mask_list.append(info["action_mask"])
            a = player.act(o[None], info["action_mask"][None], getattr(player, "eval_deterministic", True))[0]
            o, _, term, trunc, info = env.step(a)
            if term or trunc:
                o, info = env.reset()
    return np.stack(obs_list).astype(np.float32), np.stack(mask_list)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--name", required=True, help="file name without extension, e.g. fighter_ppo")
    p.add_argument("--out-dir", default=str(repo_root() / "Assets" / "Resources" / "Models"))
    p.add_argument("--vectors", type=int, default=64, help="test observations written for the Unity check")
    a = p.parse_args(argv)

    policy, state = load_agent(a.checkpoint, "cpu")
    if state["algo"] == "ppo":
        module, out_name = PPOExport(policy.agent.actor), "logits"
    else:
        module, out_name = DQNExport(policy.q_network), "q_values"
    module.eval()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / f"{a.name}.onnx"
    dummy = torch.zeros(1, OBS_SIZE)
    torch.onnx.export(module, (dummy,), str(onnx_path), input_names=["obs"], output_names=[out_name],
                      opset_version=OPSET, do_constant_folding=True)

    import onnx
    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)
    meta = {"algo": state["algo"], "checkpoint": str(Path(a.checkpoint).resolve().relative_to(repo_root())),
            "run": state.get("run", ""), "step": str(state.get("step", "")), "obs_size": str(OBS_SIZE),
            "output": out_name, "decision_period": str(state.get("env", {}).get("decision_period", 4)),
            "move_set": state.get("env", {}).get("move_set", "three")}
    for k, v in meta.items():
        model.metadata_props.add(key=k, value=str(v))
    onnx.save(model, str(onnx_path))

    obs, masks = sample_observations(policy, a.vectors)
    with torch.no_grad():
        outs = module(torch.as_tensor(obs)).numpy()
    vec_dir = RL_DIR / "exports"
    vec_dir.mkdir(exist_ok=True)
    vec_path = vec_dir / f"{a.name}.vectors.json"
    vec_path.write_text(json.dumps({"model": f"Models/{a.name}", "algo": state["algo"], "output": out_name,
                                    "obs": obs.tolist(), "masks": masks.astype(int).tolist(),
                                    "outputs": outs.tolist()}), encoding="utf-8")
    print(f"exported {state['algo']} ({a.checkpoint}, step {state.get('step')}) -> {onnx_path}")
    print(f"test vectors ({len(obs)}) -> {vec_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
