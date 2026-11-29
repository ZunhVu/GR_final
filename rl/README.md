# RL agents in Python: DQN and PPO with a gymnasium environment

This folder trains and evaluates reinforcement-learning agents for the fighting game **without Unity**. The game's
rules are ported to Python tick for tick (`fightsim/`) and wrapped as a gymnasium environment (`fightenv/`).
The agents are CleanRL's PPO and DQN, adapted to this game (`agents/`). Training and evaluation log to TensorBoard, a text log and JSON/Markdown
reports.

```
fightsim/    the game rules (port of BaseFighter, Fighter, RoundManager, ScriptedCPU, TrainingDummy, OpponentProfile)
fightenv/    gymnasium env: FightingEnv (MultiDiscrete actions), FlatActionWrapper (Discrete(18), for DQN)
agents/      cleanrl_ppo.py, cleanrl_dqn.py (CleanRL, MIT: LICENSE-cleanrl), evaluation.py, common.py (logging, curriculum, vector envs)
train.py     training CLI  ->  runs/<run-name>/
evaluate.py  evaluation CLI (checkpoints and baselines, side by side)
export_onnx.py  exports a checkpoint to ONNX for the Unity game (Assets/Resources/Models) + test vectors (exports/)
tests/       run_tests.py (16 tests), parity.py (replays Unity match logs through the simulator)
```

## Setup

Use the `mlagents` conda env (it already has torch with CUDA, gymnasium and tensorboard), or
`pip install -r rl/requirements.txt`. Run everything from the repository root:

```powershell
conda activate mlagents
python rl/tests/run_tests.py
```

## Is the simulator the same game?

`tests/parity.py` replays matches recorded in Unity by `MatchRecorder` (every command, every tick) through the
Python simulator, then compares every hit and block (tick, attacker, move, result, damage) and every round result
(end tick, winner, health, positions). All 5 recorded matches made with the current character data reproduce
**exactly** (279 hits and blocks). Logs recorded with older data (a different `dataHash`) are skipped. Positions are
computed in float32 like Unity, because an exact touch between a hitbox and a hurtbox decides a hit.

The numbers come from `Assets/Data/Character/Myrmillo/Myrmillo.asset`, which is read at start-up. If you change the
character in Unity, record a new match and run `python rl/tests/parity.py` again. Update `CURRENT_DATA_HASH` there.

## The MDP (same as `FighterAgent.cs`)

| | |
|---|---|
| Episode | one round in training (`episode="round"`); a full first-to-2 match in evaluation (`episode="match"`) |
| Decision | every 4 ticks (15 per second), held in between; an attack press is held until it comes out |
| Actions | `MultiDiscrete([3, 2, 3])`: move (stay / forward / back = block) × crouch × attack (none / attack / follow-up). The follow-up is masked unless available: `info["action_mask"]` (8) and `info["flat_action_mask"]` (18) |
| Observation | 47 numbers in [-1, 1], from the agent's side: time, health, distances, reach, both fighters' state, follow-up, opponent profile |
| Reward | + damage dealt / 100, − damage taken / 100, +1 round win, −1 round loss (optional knockdown bonus) |
| Opponents | `dummy_idle`, `dummy_block`, `dummy_attack`, `cpu`, `cpu_random`, `random`, `curriculum` |
| Curriculum | as in `config/fighter.yaml`: idle dummy (30 s rounds) → block/attack dummy (45 s) → random-style CPU (100 s), moving up at a smoothed reward of 1.5 / 0.8 |

Training-only addition: `--random-start 0.5` starts half of the training rounds from random positions. From the
fixed spawn points a random policy never reaches the idle dummy, so the first lesson would give no reward signal
at all. Evaluation always uses the real spawn points.

## Training

```powershell
python rl/train.py --algo ppo --total-steps 3000000 --run-name ppo_v1
python rl/train.py --algo dqn --total-steps 3000000 --run-name dqn_v1
tensorboard --logdir rl/runs
```

Settings: `python rl/train.py -h`. The algorithm settings are the fields of `Args` in `agents/cleanrl_ppo.py` and
`agents/cleanrl_dqn.py`, with CleanRL's names. Change them with `--set key=value`, e.g.
`--set ent_coef=0.01 --set num_minibatches=10`.

Both algorithms are [CleanRL](https://github.com/vwxyzjn/cleanrl)'s single-file implementations
(MIT, see `agents/LICENSE-cleanrl`). The algorithm code is unchanged, and every change is marked `MODIFIED` in the
file header and on the lines:

| Algorithm | Source | Changes for this game | Defaults |
|---|---|---|---|
| PPO | `cleanrl/ppo.py` | MultiDiscrete actions with invalid-action masking (`CategoricalMasked` from CleanRL's gym-microrts PPO); masks stored in the rollout; hidden size 256 | from `config/fighter.yaml`: lr 3e-4, 8 envs × 1280 steps = 10240 per update, 20 minibatches (512), 3 epochs, γ 0.99, λ 0.95, clip 0.2, ent 5e-3, clipped value loss |
| DQN | `cleanrl/dqn.py` | 18 joint actions (`FlatActionWrapper`); a stand-in for `cleanrl_utils` ReplayBuffer; no masking (an unavailable follow-up is played as "no attack") | 1 env (as in CleanRL), lr 2.5e-4, buffer 200k, batch 128, train every 4 steps, target update every 1000 steps, ε 1 → 0.05 over 25%, network 120-84 |

Shared by both: gymnasium 1.x vector envs with SAME_STEP autoreset (the behaviour CleanRL was written for), the
curriculum, and project logging. CleanRL's own TensorBoard tags (`charts/*`, `losses/*`) are kept.

Output of a run, `rl/runs/<run-name>/`:

| File | Content |
|---|---|
| `config.json` | every setting, versions and git commit |
| `train.log` | progress lines (steps/s, curriculum stage, return, win rate, damage, losses) and evaluation results |
| `tb/` | TensorBoard: CleanRL's `charts/*` (episodic return, SPS, learning rate, ε) and `losses/*` (value/policy/TD loss, entropy, KL, clip fraction, explained variance, Q-values); plus `rollout/*` (win rate, damage, play style of training episodes), `rollout_by_opponent/*`, `curriculum/*`, `eval/*` (periodic evaluations), `final_eval/*`, `time/*`, hparams |
| `checkpoints/` | `best.pt` (best evaluation score against the CPU), `latest.pt`, `step_<n>.pt`, `final.pt` |
| `eval/` | `eval_step_<n>.json`, one per periodic evaluation |
| `final_eval/` | `eval_results.json`, `eval_report.md`: final and best agent compared with the random and scripted-CPU baselines |

## Evaluation

```powershell
python rl/evaluate.py --checkpoint rl/runs/ppo_v1/checkpoints/best.pt --checkpoint rl/runs/dqn_v1/checkpoints/best.pt --baseline random --baseline cpu --matches 100
```

Evaluation plays full matches (first to 2 rounds, 100 s rounds, real spawn points) against each opponent. Each
policy plays the same seeded matches. It reports the match win rate with a 95% Wilson interval, round win rate,
damage dealt and taken per round, KO share and round length. It also reports play style: attacks per round, whiff
rate, hits vs blocked, low-attack share, blocks, counter hits, and follow-up use after a hit and after a block.
The score used to pick `best.pt` is the mean match win rate against `cpu` and `cpu_random`.

Baselines: `random` (uniform valid actions), `idle` (never acts), `cpu` (the ScriptedCPU playing the agent's side).
PPO is evaluated by sampling its policy and DQN greedily (`--deterministic yes/no` to change).

TensorBoard 2.20 needs `pkg_resources`, which setuptools 81+ removed. Start it with the launcher:
`python rl/tensorboard_launch.py --logdir rl/runs`.

## Playing against the agents in Unity

In the game: **Play → Versus → pick both fighters**, then use the button under each side ("P1: …", "P2: …") to choose
**Player**, **Scripted CPU**, **PPO agent** or **DQN agent** for that side (only one Player; no Player = watch two AIs) → Start. `NeuralOpponent.cs` runs the exported network with Unity's Inference Engine and
reproduces the training environment (same 47 observations, a decision every 4 ticks, the same masking).

The networks in the game are `Assets/Resources/Models/fighter_ppo.onnx` and `fighter_dqn.onnx`. To replace them with a
newly trained policy:

```powershell
python rl/export_onnx.py --checkpoint rl/runs/<run>/checkpoints/best.pt --name fighter_ppo
python rl/export_onnx.py --checkpoint rl/runs/<run>/checkpoints/best.pt --name fighter_dqn
```

Then, in Unity, run **Tools > Fighting Game > Check Neural Opponent Models**: Unity's outputs must equal PyTorch's for the
recorded observations. **Play Test Neural Opponents** plays fast-forwarded matches against each opponent.

The current exports are the smoke-test policies: PPO `smoke_cleanrl_ppo/final.pt` and DQN `smoke_cleanrl_dqn/step_100000.pt`.
The final DQN checkpoint never approaches a passive opponent (see `SMOKE_TEST_REPORT.md`); the 100k one attacks every
opponent and wins 95% against both CPUs.

## Not covered yet

- **Self-play.** The opponents are the dummy and the scripted CPU only.
