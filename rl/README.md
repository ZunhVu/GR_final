# Reinforcement learning for the fighting game

This folder trains PPO and DQN agents to play the game, evaluates them, and exports them to Unity, where you can play
against them. Unity is not needed for training: the game's rules are ported to Python tick for tick and wrapped as a
[gymnasium](https://gymnasium.farama.org/) environment. The agents are [CleanRL](https://github.com/vwxyzjn/cleanrl)'s
single-file PPO and DQN, adapted to this game.

```
fightsim/  ──►  fightenv/  ──►  agents/ + train.py  ──►  evaluate.py  ──►  export_onnx.py  ──►  Unity
game rules      gymnasium env    learning              matches,           .onnx model         NeuralOpponent.cs
(Python port)   (the MDP)        (PPO, DQN)            reports            + test vectors
```

## Contents

1. [Quick start](#quick-start)
2. [Code map](#code-map)
3. [The MDP](#the-mdp)
4. [Opponents, curriculum and self-play](#opponents-curriculum-and-self-play)
5. [The algorithms](#the-algorithms)
6. [Training](#training)
7. [Evaluation](#evaluation)
8. [Using an agent in Unity](#using-an-agent-in-unity)
9. [Is the simulator the same game?](#is-the-simulator-the-same-game)
10. [Current agents](#current-agents)
11. [Limitations](#limitations)

## Quick start

Use the `mlagents` conda env (Python 3.10, torch 2.5.1 + CUDA, gymnasium 1.4, tensorboard 2.20), or
`pip install -r rl/requirements.txt`. Run everything from the repository root.

```powershell
conda activate mlagents
python rl/tests/run_tests.py
python rl/train.py --algo ppo --total-steps 2000000 --run-name my_ppo --async-envs
python rl/train.py --algo dqn --total-steps 1500000 --run-name my_dqn --device cpu
python rl/tensorboard_launch.py --logdir rl/runs
python rl/evaluate.py --checkpoint rl/runs/my_ppo/checkpoints/final.pt --checkpoint rl/runs/my_dqn/checkpoints/final.pt --baseline cpu
python rl/export_onnx.py --checkpoint rl/runs/my_ppo/checkpoints/final.pt --name fighter_ppo
```

In order: run the tests, train PPO, train DQN, watch TensorBoard at http://localhost:6006, compare the two agents,
and put one in the game. Expect a few hours per training run (see [Training](#training)). Use
`tensorboard_launch.py`, not plain `tensorboard`: TensorBoard 2.20 needs `pkg_resources`, which setuptools 81+
removed, and the launcher works around it.

## Code map

| Path | What it is | Read it for |
|---|---|---|
| `fightenv/env.py` | **`FightingEnv`**, the gymnasium env, and `FlatActionWrapper` (18 actions, for DQN) | **the MDP**: observations (`_observe_for`), action masks (`_branch_mask`), rewards (`_on_hit`, `_round_result`), opponent choice (`_choose_opponent`) |
| `agents/cleanrl_ppo.py` | CleanRL PPO, adapted | the learning algorithm; changes marked `MODIFIED` |
| `agents/cleanrl_dqn.py` | CleanRL DQN, adapted | the same |
| `agents/selfplay.py` | `FrozenPolicy` (a numpy copy of a network), `SelfPlayPool` | self-play |
| `agents/common.py` | `Curriculum`, vector envs, logging, episode statistics | what both algorithms share |
| `agents/evaluation.py` | playing full matches, metrics, `eval_report.md` | evaluation |
| `train.py` | training command line: args → envs → PPO/DQN → evaluations, checkpoints, TensorBoard | how a run works |
| `evaluate.py` | evaluation command line | comparing agents |
| `export_onnx.py` | checkpoint → `Assets/Resources/Models/<name>.onnx` + `rl/exports/<name>.vectors.json` | getting an agent into Unity |
| `fightsim/` | the game rules: `fighter.py` (movement, attacks, blocking, stun), `match.py` (rounds, timer), `data.py` (frame data), `controllers.py` (scripted CPU, dummies), `profile.py` (opponent profile) | only if you need the game's details |
| `tests/run_tests.py`, `tests/parity.py` | 20 unit tests; replaying Unity matches through the simulator | examples of using the env |
| `tensorboard_launch.py` | starts TensorBoard (see Quick start) | |

**Suggested reading order:** this README → `fightenv/env.py` → `agents/cleanrl_ppo.py` (the `MODIFIED` lines) →
`agents/selfplay.py` → `train.py`.

## The MDP

The same MDP as the Unity agent, `Assets/Scripts/FighterAgent.cs`.

| | |
|---|---|
| **Episode** | one round in training (`episode="round"`); a whole first-to-2 match in evaluation (`episode="match"`) |
| **Step** | one decision, held for 4 ticks (`decision_period`): 15 decisions per second at 60 ticks per second. An attack press is held until the attack comes out |
| **Actions** | `MultiDiscrete([3, 2, 3])`, 18 combinations (see below) |
| **Observation** | 47 numbers in [-1, 1], seen from the agent's side: + is toward the opponent (see below) |
| **Reward** | damage dealt and taken, plus a result at the end of the round (see below) |

### Actions

| Branch | Choices |
|---|---|
| move | 0 stay, 1 forward, 2 back (moving back while attacked = **blocking**) |
| crouch | 0 no, 1 yes (crouch + attack = the low attack; crouch + back = low block) |
| attack | 0 none, 1 attack (stab, or low stab when crouching), 2 follow-up (heavy slash) |

The follow-up only works for 8 ticks after an attack, so it is masked the rest of the time:
`info["action_mask"]` (3 + 2 + 3 booleans) for PPO, `info["flat_action_mask"]` (18) for DQN. DQN uses
`FlatActionWrapper`, where the action is `move * 6 + crouch * 3 + attack`. DQN is not masked: an unavailable
follow-up is played as "no attack". `move_set="one"` (stab only, no low attack or follow-up) is a simpler variant.

### Observations (47)

| # | Group | Values |
|---|---|---|
| 3 | time and health | round time left, own health, opponent health |
| 5 | space | distance, room behind me, room behind the opponent, "my stab reaches", "my low stab reaches" |
| 14 × 2 | each fighter (me, then the opponent) | can act, crouching, hitstun, blockstun, knocked down, stun time left; attack phase (startup / active / recovery); which attack (stab / low stab / follow-up); recovery time left; walking speed toward / away |
| 4 | follow-up | mine available, mine available after a block, its time left, the opponent's available |
| 7 | opponent profile | how this opponent has played this round: block rate, share of crouching blocks, attack rate, share of lows, follow-up after a blocked attack, attacks right after blockstun, whiff rate (moving averages, reset every round) |

### Rewards

| Event | Reward | Setting |
|---|---|---|
| damage dealt | `+ damage / max health` × 1.0 | `damage_dealt_reward` |
| damage taken | `− damage / max health` × 1.0 | `damage_taken_penalty` |
| round won | **+1** | `win_reward` |
| round lost | **−1** | `loss_penalty` |
| draw by time-out (equal health) | **−0.5** | `timeout_draw_reward` |
| draw by double K.O. | **0** | `double_ko_reward` |
| knockdown caused | 0 (off) | `knockdown_bonus` |

Max health is 100, so a stab is +0.04, a low stab +0.03, and the follow-up +0.15. A blocked attack still does chip
damage: +0.01 for a stab or low stab, +0.02 for the follow-up. All the damage in a round adds up to at most +1, as
large as the win. A perfect round is worth +2. The time-out penalty means waiting out the clock is worse than
trying. A round that ends on time with unequal health is won by the one with more health.

## Opponents, curriculum and self-play

| Opponent | Behaviour |
|---|---|
| `dummy_idle` | stands still |
| `dummy_block` | blocks everything (crouching against lows), then **attacks back** when blockstun ends: 50% of the time after a blocked attack, always after a blocked follow-up (which is −12 on block). Then blocks again |
| `dummy_attack` | stands in place and attacks all the time (random attack, then the follow-up) |
| `cpu` | the game's `ScriptedCPU` |
| `cpu_random` | the scripted CPU with a new random style every round |
| `random` | uniformly random valid actions |
| `self_play` | a snapshot of the agent itself (see below) |
| `policy` | one fixed network (`opponent_policy`), e.g. another trained agent |
| `curriculum` | the default for training (see below) |

**Curriculum** (`--opponent curriculum`). Training goes through four stages. It moves up when the mean return of
the last 100 rounds reaches the threshold, after a minimum number of rounds in the stage:

| Stage | Opponent | Round length | Move up at | Min. rounds |
|---|---|---|---|---|
| 0 | idle dummy | 30 s | 1.5 | 200 |
| 1 | block dummy or attack dummy (half each) | 45 s | 0.8 | 500 |
| 2 | random-style CPU | 100 s | 1.0 | 500 |
| 3 | **self-play** | 100 s | (last stage) | |

In stages 1 and 2, 10% of rounds replay an earlier stage so the agent doesn't forget it. Half of the training rounds
start from random positions (`--random-start 0.5`): from the real spawn points a random policy never reaches the idle
dummy, so the first stage would give no reward at all. Evaluation always uses the real spawn points.

**Self-play** (stage 3, `agents/selfplay.py`):

- A **snapshot** of the network, a frozen numpy copy, joins a pool when the stage starts and then every 50k steps
  (`--snapshot-interval`). The pool keeps the newest 10 (`--pool-size`).
- In each round, 70% of the time (`--self-play-share`) the opponent is a snapshot: half of those the newest one
  (`--self-play-latest-share`), otherwise a random older one, so the agent doesn't just learn to beat its latest self.
- The other 30% are the scripted opponents (10% idle dummy, 40% block/attack dummy, 50% random CPU), so it doesn't
  forget them.
- A snapshot plays exactly like the agent: its own 47 observations from its side, its own opponent profile, the same
  timing and masking. PPO snapshots sample their policy; DQN snapshots are greedy with 5% random actions.
- Only the agent's own side is learned from. The snapshot is part of the environment.
- `--no-self-play` stops the curriculum at stage 2.

The win rate against the newest snapshot stays around 50% however good the agent gets. To see progress, look at the
win rate against older snapshots (`rollout_by_opponent/self_past`), which should stay higher, and at the **reference
agents**. These are fixed agents that every evaluation also plays (`--ref-agents`). By default they are the two
earlier agents, shown as `agent:ppo_v1` (`smoke_cleanrl_ppo/final.pt`) and `agent:dqn_v1`
(`smoke_cleanrl_dqn/step_100000.pt`).

## The algorithms

Both are CleanRL's single-file implementations (MIT, `agents/LICENSE-cleanrl`). The algorithm code is unchanged.
Each change is listed in the file header and marked `MODIFIED` on its lines.

| | PPO (`cleanrl/ppo.py`) | DQN (`cleanrl/dqn.py`) |
|---|---|---|
| Actions | MultiDiscrete with masking (`CategoricalMasked`, from CleanRL's gym-microrts PPO); masks stored in the rollout | 18 joint actions, no masking |
| Network | actor and critic, 2 × 256, tanh | 120-84, ReLU |
| Defaults | lr 3e-4 (annealed), 8 envs × 1280 steps = 10,240 per update, 20 minibatches, 3 epochs, γ 0.99, λ 0.95, clip 0.2, entropy 5e-3, clipped value loss | 1 env, lr 2.5e-4, buffer 200k, batch 128, learning starts at 10k, train every 4 steps, target update every 1000 steps, ε 1 → 0.05 over 25% of training |
| Also changed | | a stand-in for CleanRL's replay buffer (no `cleanrl_utils` dependency) |

Shared: gymnasium 1.x vector envs with `SAME_STEP` autoreset (the behaviour CleanRL was written for), the
curriculum, self-play and logging. CleanRL's TensorBoard tags (`charts/*`, `losses/*`) are kept.

## Training

The commands that trained the current agents (`ppo_selfplay_v2`, `dqn_selfplay_v2`):

```powershell
python rl/train.py --algo ppo --total-steps 2000000 --run-name ppo_selfplay_v2 --async-envs --eval-interval 250000 --eval-matches 10 --final-eval-matches 20
python rl/train.py --algo dqn --total-steps 1500000 --run-name dqn_selfplay_v2 --device cpu --eval-interval 250000 --eval-matches 10 --final-eval-matches 20 --log-interval 25000
```

- A **step** is one decision of one env (4 game ticks). `--total-steps` counts all envs together, like CleanRL's
  `total_timesteps`: PPO's 2M steps are 250k per env. Without `--total-steps`, both algorithms run 2M.
- The curriculum is shared by all envs: every finished round, from any env, counts toward the stage.
- **Time.** The two runs above ran at the same time on one PC and took about 2 h 20 min of training each, plus about
  8 min for the final evaluation. PPO averaged about 230 steps/s; DQN started at about 500 steps/s and dropped to
  about 160 once self-play started and both runs shared the CPU. Alone, a run is faster.
- `--device` defaults to `auto` (CUDA when available): PPO trained on the GPU. DQN is faster on the CPU (about 470
  against 200 steps/s at the start of the run): its batches are small, so the GPU only adds transfer time.
- `--async-envs` runs PPO's 8 envs in subprocesses, which is faster.
- `--final-eval-matches` defaults to 50 matches per opponent; 20 was used above to save time.
- Algorithm settings are the fields of `Args` in the two algorithm files, with CleanRL's names. Change them with
  `--set`, e.g. `--set ent_coef=0.01 --set learning_rate=1e-4`.
- Don't name a run `ppo_v1` or `dqn_v1`: those are the reference agents' names.

Main options (`python rl/train.py -h` lists all):

| Group | Options |
|---|---|
| run | `--algo`, `--total-steps`, `--run-name`, `--seed`, `--device`, `--num-envs`, `--async-envs`, `--set` |
| MDP | `--timeout-draw-reward`, `--double-ko-reward`, `--knockdown-bonus`, `--decision-period`, `--move-set`, `--no-profile`, `--agent-side` |
| opponents | `--opponent`, `--dummy-counter-chance`, `--dummy-counter-follow-up-chance`, `--random-start` |
| curriculum | `--curriculum-thresholds`, `--curriculum-min-lesson`, `--curriculum-round-seconds` |
| self-play | `--no-self-play`, `--self-play-share`, `--self-play-latest-share`, `--snapshot-interval`, `--pool-size`, `--snapshot-dqn-epsilon`, `--ref-agents` |
| logging | `--log-interval`, `--eval-interval`, `--eval-matches`, `--eval-opponents`, `--final-eval-matches`, `--final-eval-opponents`, `--checkpoint-interval` |

A run writes `rl/runs/<run-name>/`:

| File | Content |
|---|---|
| `config.json` | every setting, package versions and the git commit |
| `train.log` | progress lines (steps/s, stage, return, win rate, damage, losses), curriculum and snapshot events, evaluation results |
| `tb/` | TensorBoard (see below) |
| `checkpoints/` | `best.pt` (best evaluation score), `latest.pt`, `step_<n>.pt` every 500k steps, `final.pt` |
| `eval/` | `eval_step_<n>.json`, one per periodic evaluation (every 250k steps) |
| `final_eval/` | `eval_results.json` and `eval_report.md`: the final and best agent and the random and CPU baselines, against every opponent and the reference agents |
| `summary.json` | totals, best score, evaluation history, self-play pool |

TensorBoard tags:

| Tag | Shows |
|---|---|
| `charts/*` | episodic return and length, steps/s, learning rate, ε (CleanRL) |
| `losses/*` | PPO: value and policy loss, entropy, KL, clip fraction, explained variance. DQN: TD loss, Q-values |
| `rollout/*` | training rounds: win and draw rate, damage, play style |
| `rollout_by_opponent/<name>/*` | the same per opponent, including `self_latest` and `self_past` |
| `curriculum/*` | stage, smoothed reward, round length, stage changes |
| `self_play/*` | pool size, snapshots added |
| `eval/<opponent>/*`, `final_eval/*` | evaluation results, including `agent:*` reference opponents, time-out draws and double K.O.s |
| `time/*` | steps per second, elapsed minutes |

## Evaluation

```powershell
python rl/evaluate.py --checkpoint rl/runs/ppo_selfplay_v2/checkpoints/final.pt --checkpoint rl/runs/dqn_selfplay_v2/checkpoints/final.pt --baseline random --baseline cpu --matches 100
```

Every policy plays the same seeded full matches (first to 2 rounds, 100 s rounds, real spawn points) against each
opponent. The report (`eval_report.md` + JSON + TensorBoard) gives:

- **results:** match win rate with a 95% Wilson interval, round win rate, damage dealt and taken per round, share of
  wins by K.O., round length, return, and draws split into time-outs and double K.O.s
- **play style:** attacks per round, whiff rate, hits vs blocked, share of lows, blocks, counter hits, follow-up use
  after a hit and after a block
- **score:** the mean match win rate against `cpu`, `cpu_random`, `dummy_block` and the reference agents. Training
  uses it to pick `best.pt`.

| Option | Use |
|---|---|
| `--baseline random/idle/cpu` | compare with a random player, one that never acts, or the scripted CPU playing the agent's side |
| `--vs name=checkpoint` | add a trained agent as an opponent (repeatable); it shows up as `agent:name` |
| `--vs-epsilon 0.05` | 5% random actions for DQN opponents. Without it, a greedy DQN against a greedy DQN plays the same match every time |
| `--deterministic yes/no` | by default PPO samples its policy and DQN is greedy; `no` gives DQN 5% random actions |
| `--opponents`, `--matches`, `--seed`, `--out` | which opponents, how many matches each, the seed, the output folder |

Round robin between agents:

```powershell
python rl/evaluate.py --checkpoint A.pt --checkpoint B.pt --opponents cpu,cpu_random,dummy_block --vs a=A.pt --vs b=B.pt --vs-epsilon 0.05 --deterministic no --matches 40 --out rl/eval_reports/a_vs_b
```

## Using an agent in Unity

In the game: **Play → Versus → pick both fighters**. Then use the button under each side to choose **Player**,
**Scripted CPU**, **PPO agent** or **DQN agent** (only one Player; with no Player you watch two AIs), and Start.
`Assets/Scripts/NeuralOpponent.cs` runs the network with Unity's Inference Engine and plays exactly like the training
env: the same 47 observations, a decision every 4 ticks, the same masking.

The game loads `Assets/Resources/Models/fighter_ppo.onnx` and `fighter_dqn.onnx`. To put a new agent in:

```powershell
python rl/export_onnx.py --checkpoint rl/runs/<run>/checkpoints/final.pt --name fighter_ppo
python rl/export_onnx.py --checkpoint rl/runs/<run>/checkpoints/final.pt --name fighter_dqn
```

The network's interface is input `obs` [1, 47], output `logits` [1, 8] (PPO) or `q_values` [1, 18] (DQN). The game
does the masking and sampling. The export also writes `rl/exports/<name>.vectors.json`, which holds observations from
real games and PyTorch's outputs for them. In Unity:

- **Tools > Fighting Game > Check Neural Opponent Models** checks that Unity's outputs equal PyTorch's.
- **Tools > Fighting Game > Play Test Neural Opponents** plays fast-forwarded matches with every controller on each
  side.

To play an agent that isn't `fighter_ppo` / `fighter_dqn`, export it under another name and drag the `.onnx` into the
`ppoModel` / `dqnModel` field of `MatchSetup`.

## Is the simulator the same game?

`tests/parity.py` replays matches recorded in Unity by `MatchRecorder` (every command on every tick) through the
simulator. It compares every hit and block (tick, attacker, move, result, damage) and every round result (end tick,
winner, health, positions). It reads the logs in `rl/tests/data/match_logs` and `MatchLogs/`. Positions are computed
in float32 like Unity, because an exact touch between a hitbox and a hurtbox decides whether an attack hits.

- Each log is replayed with the character numbers it was recorded with: `DATA_BY_HASH` in `parity.py` maps the
  log's `dataHash` to a version of Myrmillo in `fightsim/data.py`:

  | dataHash | Version | Low stab |
  |---|---|---|
  | `f1f5ed53` | `MYRMILLO_FREEZE_V1`, freeze commit (25 Nov) | 4 damage, no extended hurtbox |
  | `1911dded` | `MYRMILLO_AGENTS_V1`, first agents commit (29 Nov) | 4 damage, extended hurtbox |
  | `6e3adf82` | `MYRMILLO`, **current** (since 1 Dec, = `Myrmillo.asset`) | **3 damage**, extended hurtbox |

  All 36 logs with these numbers reproduce **exactly**. A log with an unknown hash is replayed with the current asset
  and counted if it matches; the 2 logs from before the freeze (follow-up recovery 30) are skipped.
- Training and evaluation read `Assets/Data/Character/Myrmillo/Myrmillo.asset` at start-up, so they follow edits
  made in Unity. The v2 agents trained with the current numbers (low stab 3); the v1 agents with the freeze numbers.
- The test `asset_matches_builtin_data` checks that `MYRMILLO` equals the asset. If you change the asset again:
  update `MYRMILLO` (keep the old one as a new `MYRMILLO_..._V*`), record a match in Unity, add its `dataHash` to
  `DATA_BY_HASH`, and run `python rl/tests/parity.py`.

## Current agents

| Model file | Agent | Trained |
|---|---|---|
| `fighter_ppo.onnx` | PPO v2, `runs/ppo_selfplay_v2/checkpoints/final.pt` | 2M steps with self-play |
| `fighter_dqn.onnx` | DQN v2, `runs/dqn_selfplay_v2/checkpoints/final.pt` | 1.5M steps with self-play |
| `fighter_ppo_v1.onnx` | PPO v1, `runs/smoke_cleanrl_ppo/checkpoints/final.pt` | 594k steps, no self-play |
| `fighter_dqn_v1.onnx` | DQN v1, `runs/smoke_cleanrl_dqn/checkpoints/step_100000.pt` | 100k steps, no self-play |

Both v2 agents beat every scripted opponent and both v1 agents in 100% of matches, and DQN v2 beats PPO v2 40–0.
PPO v2 never blocks; DQN v2 blocks and punishes. Details: `SELFPLAY_SMOKE_TEST_REPORT.md` (v2) and
`SMOKE_TEST_REPORT.md` (v1). One seed each, so these are smoke tests, not final results.

## Limitations

- **No league play.** Self-play only uses the agent's own snapshots. PPO and DQN never train against each other,
  which is why PPO v2 never had to learn to deal with blocking.
- **The scripted CPU is weak.** Every v2 agent beats it 100%, so it no longer tells good agents apart. The reference
  agents and the round robin do.
- **One seed per algorithm** so far, and different step counts for PPO and DQN.
- **The character asset and the built-in data differ** (see [above](#is-the-simulator-the-same-game)), so the
  simulator hasn't been checked against Unity since the low stab change.
