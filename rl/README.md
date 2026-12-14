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
7. [Hyperparameter search](#hyperparameter-search)
8. [Evaluation](#evaluation)
9. [Using an agent in Unity](#using-an-agent-in-unity)
10. [Is the simulator the same game?](#is-the-simulator-the-same-game)
11. [Current agents](#current-agents)
12. [Limitations](#limitations)

## Quick start

Use the `mlagents` conda env (Python 3.10, torch 2.5.1 + CUDA, gymnasium 1.4, tensorboard 2.20), or
`pip install -r rl/requirements.txt`. Run everything from the repository root.

```powershell
conda activate mlagents
python rl/tests/run_tests.py
python rl/train.py --algo ppo --total-steps 2000000 --run-name my_ppo --async-envs
python rl/train.py --algo dqn --total-steps 2000000 --run-name my_dqn --device cpu
python rl/tensorboard_launch.py --logdir rl/runs
python rl/evaluate.py --checkpoint rl/runs/my_ppo/checkpoints/final.pt --checkpoint rl/runs/my_dqn/checkpoints/final.pt --baseline cpu
python rl/export_onnx.py --checkpoint rl/runs/my_ppo/checkpoints/final.pt --name fighter_ppo
```

In order: run the tests, train PPO, train DQN, watch TensorBoard at http://localhost:6006, compare the two agents,
and put one in the game. Expect a few hours per training run (see [Training](#training)). Use
`tensorboard_launch.py`, not plain `tensorboard`: TensorBoard 2.20 needs `pkg_resources`, which setuptools 81+
removed, and the launcher works around it. In the Claude desktop app, `.claude/launch.json` has four TensorBoard
servers: `tensorboard` (every run in `rl/runs`, port 6006), `tensorboard-v2-hard` (the two v2-hard runs, 6007),
`tensorboard-tuned` (the tuned runs next to the v2-hard runs, 6008) and `tensorboard-hpsearch` (both searches, with
the HParams tab, 6009).

## Code map

| Path | What it is | Read it for |
|---|---|---|
| `fightenv/env.py` | **`FightingEnv`**, the gymnasium env, and `FlatActionWrapper` (18 actions, for DQN) | **the MDP**: observations (`_observe_for`), action masks (`_branch_mask`), rewards (`_on_hit`, `_round_result`), opponent choice (`_choose_opponent`) |
| `fightenv/vector.py` | the registered env ids, `make_single_env` (`gymnasium.make` + `RecordEpisodeStatistics`), `make_vec_env`, `finished_episodes` | how training and evaluation build their envs |
| `agents/cleanrl_ppo.py` | CleanRL PPO, adapted | the learning algorithm; changes marked `MODIFIED` |
| `agents/cleanrl_dqn.py` | CleanRL DQN, adapted | the same |
| `agents/selfplay.py` | `FrozenPolicy` (a numpy copy of a network), `SelfPlayPool` | self-play |
| `agents/common.py` | `Curriculum`, logging, CSV logs, episode statistics | what both algorithms share |
| `agents/evaluation.py` | playing full matches in a vector env, metrics, `eval_report.md` / `.json` / `.csv` | evaluation |
| `train.py` | training command line: args → envs → PPO/DQN → evaluations, checkpoints, TensorBoard | how a run works |
| `evaluate.py` | evaluation command line | comparing agents |
| `export_onnx.py` | checkpoint → `Assets/Resources/Models/<name>.onnx` + `rl/exports/<name>.vectors.json` | getting an agent into Unity |
| `fightsim/` | the game rules: `fighter.py` (movement, attacks, blocking, stun), `match.py` (rounds, timer), `data.py` (frame data), `controllers.py` (scripted CPU, dummies), `profile.py` (opponent profile) | only if you need the game's details |
| `hpsearch.py` | random search over the PPO / DQN settings; each trial is the first part of a full `train.py` run | tuning |
| `tests/run_tests.py`, `tests/parity.py` | 28 unit tests; replaying Unity matches through the simulator | examples of using the env |
| `tensorboard_launch.py` | starts TensorBoard (see Quick start) | |

**Suggested reading order:** this README → `fightenv/env.py` → `agents/cleanrl_ppo.py` (the `MODIFIED` lines) →
`agents/selfplay.py` → `train.py`.

## The MDP

The same MDP as the agents in the game (`Assets/Scripts/NeuralOpponent.cs`, which builds its observations with
`FighterObservations.cs`).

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
follow-up is played as "no attack".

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
| `cpu_random_fast` | the same random styles, but deciding and reacting every 2–6 ticks instead of 4–16 (Python only) |
| `cpu_punisher` | blocks what will reach, walks in and punishes whiffs and unsafe attacks, after a 2–5 tick reaction delay; guards more against attack spam (Python only) |
| `random` | uniformly random valid actions |
| `self_play` | a snapshot of the agent itself (see below) |
| `policy` | one fixed network (`opponent_policy`); not used by training or evaluation |
| `curriculum` | the default for training (see below) |

**Curriculum** (`--opponent curriculum`). Training goes through five stages. It moves up when the mean return of
the last 100 rounds reaches the threshold, after a minimum number of rounds in the stage:

| Stage | Opponent | Round length | Move up at | Min. rounds | Max. rounds |
|---|---|---|---|---|---|
| 0 | idle dummy | 30 s | 1.5 | 200 | |
| 1 | block dummy or attack dummy (half each) | 45 s | 0.8 | 500 | |
| 2 | random-style CPU | 100 s | 1.0 | 500 | |
| 3 | **hard CPUs**: 40% punisher, 40% fast random CPU, 20% random CPU | 100 s | 1.0 | 500 | 1500 |
| 4 | **self-play** | 100 s | (last stage) | | |

The hard stage moves on after 1500 rounds even below its threshold, so an opponent the agent can't beat yet can't
stall training (the log says which happened). `--no-hard-stage` leaves it out: self-play is then stage 3, as in the
v2 runs. Its options: `--hard-stage-threshold`, `--hard-stage-min-lesson`, `--hard-stage-max-lesson`,
`--hard-stage-round-seconds`.

In stages 1 to 3, 10% of rounds replay an earlier stage so the agent doesn't forget it. Half of the training rounds
start from random positions (`--random-start 0.5`): from the real spawn points a random policy never reaches the idle
dummy, so the first stage would give no reward at all. Evaluation always uses the real spawn points.

**Self-play** (stage 4, or 3 with `--no-hard-stage`; `agents/selfplay.py`):

- A **snapshot** of the network, a frozen numpy copy, joins a pool when the stage starts and then every 50k steps
  (`--snapshot-interval`). The pool keeps the newest 10 (`--pool-size`).
- In each round, 70% of the time (`--self-play-share`) the opponent is a snapshot: half of those the newest one
  (`--self-play-latest-share`), otherwise a random older one, so the agent doesn't just learn to beat its latest self.
- The other 30% are the scripted opponents (10% idle dummy, 30% block/attack dummy, 30% random CPU, 30% hard CPUs;
  without the hard stage 10/40/50 over the first three), so it doesn't forget them.
- A snapshot plays exactly like the agent: its own 47 observations from its side, its own opponent profile, the same
  timing and masking. PPO snapshots sample their policy; DQN snapshots are greedy with 5% random actions.
- Only the agent's own side is learned from. The snapshot is part of the environment.
- `--no-self-play` stops the curriculum before self-play (at the hard stage, or stage 2 without it).

**Agents never fight other agents.** A snapshot is always the agent's own network. PPO and DQN never play each
other, and neither plays an earlier agent (v1, v2), in training or in evaluation: evaluations use the scripted
opponents only, so every agent is measured against the same fixed opponents.

The win rate against the newest snapshot stays around 50% however good the agent gets. To see progress, look at the
win rate against older snapshots (`rollout_by_opponent/self_past`), which should stay higher, and at the evaluation
against the hard CPUs.

## The algorithms

Both are CleanRL's single-file implementations (MIT, `agents/LICENSE-cleanrl`). The algorithm code is unchanged.
Each change is listed in the file header and marked `MODIFIED` on its lines.

| | PPO (`cleanrl/ppo.py`) | DQN (`cleanrl/dqn.py`) |
|---|---|---|
| Actions | MultiDiscrete with masking (`CategoricalMasked`, from CleanRL's gym-microrts PPO); masks stored in the rollout | 18 joint actions, no masking |
| Network | actor and critic, 2 × 512, tanh | 120-84, ReLU (`hidden_sizes`) |
| Defaults (tuned, see [Hyperparameter search](#hyperparameter-search)) | lr 6.73e-4 (annealed), 8 envs × 640 steps = 5,120 per update, 20 minibatches of 256, 4 epochs, γ 0.98, λ 0.9, clip 0.3, entropy 6.48e-3, clipped value loss | 1 env, lr 5.11e-5, buffer 100k, batch 256, learning starts at 10k, train every 8 steps, target update every 500 steps, ε 1 → 0.1 over 43.4% of training |
| Also changed | | a stand-in for CleanRL's replay buffer (no `cleanrl_utils` dependency) |

Shared: the curriculum, self-play and logging. CleanRL's TensorBoard tags (`charts/*`, `losses/*`) are kept.

**Gymnasium** (`fightenv/vector.py`). The game is registered as two gymnasium envs:

| Env id | Actions | Used by |
|---|---|---|
| `FightingGame-v0` | `MultiDiscrete([3, 2, 3])`: move, crouch, attack (mask in `info["action_mask"]`) | PPO |
| `FightingGameFlat-v0` | `Discrete(18)`: the joint actions, `a = move * 6 + crouch * 3 + attack` | DQN |

Every env is made with `gymnasium.make` (so gymnasium's env checker and order enforcing run) and wrapped in
`RecordEpisodeStatistics`, which gives CleanRL's episode return and length (`charts/episodic_return`). Training and
evaluation run them in gymnasium 1.x vector envs (`SyncVectorEnv`, or `AsyncVectorEnv` with `--async-envs`) with
`SAME_STEP` autoreset, the behaviour CleanRL was written for. The curriculum and self-play reach the envs through
the vector env's `call` (`set_curriculum`, `set_self_play_pool`).

```python
import fightenv, gymnasium as gym
env = gym.make("FightingGame-v0", opponent="cpu_punisher")
envs = fightenv.make_vec_env(8, {"opponent": "curriculum"}, seed=1)
```

## Training

The commands that trained the current agents, `ppo_v2_tuned` and `dqn_v2_tuned` (with the hard stage and the tuned
settings, both the defaults; the same 2M-step budget for both, for a fair comparison):

```powershell
python rl/train.py --algo ppo --total-steps 2000000 --run-name ppo_v2_tuned --async-envs --eval-interval 250000 --eval-matches 10 --final-eval-matches 20
python rl/train.py --algo dqn --total-steps 2000000 --run-name dqn_v2_tuned --device cpu --eval-interval 250000 --eval-matches 10 --final-eval-matches 20 --log-interval 25000
```

The v2-hard runs (`ppo_v2_hard`, `dqn_v2_hard`) used the same commands with the previous settings; to train them
again, add:

```powershell
--set learning_rate=3e-4 --set num_steps=1280 --set update_epochs=3 --set ent_coef=5e-3 --set gamma=0.99 --set gae_lambda=0.95 --set clip_coef=0.2 --set hidden_size=256
--set learning_rate=2.5e-4 --set buffer_size=200000 --set batch_size=128 --set target_network_frequency=1000 --set train_frequency=4 --set exploration_fraction=0.25 --set end_e=0.05
```

(the first line for PPO, the second for DQN).

Rounds against the punisher last longer (it blocks and waits), so expect fewer steps per second in stage 3.

The commands that trained the v2 agents (`ppo_selfplay_v2`, `dqn_selfplay_v2`); add `--no-hard-stage` and the
previous settings above to train them the same way now (their evaluations also played the v1 agents, which no longer
happens):

```powershell
python rl/train.py --algo ppo --total-steps 2000000 --run-name ppo_selfplay_v2 --async-envs --eval-interval 250000 --eval-matches 10 --final-eval-matches 20
python rl/train.py --algo dqn --total-steps 1500000 --run-name dqn_selfplay_v2 --device cpu --eval-interval 250000 --eval-matches 10 --final-eval-matches 20 --log-interval 25000
```

- A **step** is one decision of one env (4 game ticks). `--total-steps` counts all envs together, like CleanRL's
  `total_timesteps`: PPO's 2M steps are 250k per env. Without `--total-steps`, both algorithms run 2M.
- The curriculum is shared by all envs: every finished round, from any env, counts toward the stage.
- **Time** on one PC (6 cores / 12 threads, CUDA GPU), each run sharing the machine with other jobs:
  `ppo_v2_tuned` 65 min (about 510 steps/s with `--async-envs`), `dqn_v2_tuned` 80 min (about 420 steps/s), plus
  about 7 min each for the final evaluation. The v2-hard runs took 74 and 90 min; the older v2 runs about 2 h 20 min
  each without `--async-envs`.
- `--device` defaults to `auto` (CUDA when available): PPO trained on the GPU. DQN is faster on the CPU (about 470
  against 200 steps/s at the start of the run): its batches are small, so the GPU only adds transfer time.
- `--async-envs` runs PPO's 8 envs in subprocesses, which is faster.
- `--final-eval-matches` defaults to 50 matches per opponent; 20 was used above to save time.
- Algorithm settings are the fields of `Args` in the two algorithm files, with CleanRL's names. Change them with
  `--set`, e.g. `--set ent_coef=0.01 --set learning_rate=1e-4`.

Main options (`python rl/train.py -h` lists all):

| Group | Options |
|---|---|
| run | `--algo`, `--total-steps`, `--run-name`, `--seed`, `--device`, `--num-envs`, `--async-envs`, `--set`, `--stop-at-step` |
| MDP | `--timeout-draw-reward`, `--double-ko-reward`, `--knockdown-bonus`, `--decision-period`, `--no-profile`, `--agent-side` |
| opponents | `--opponent`, `--dummy-counter-chance`, `--dummy-counter-follow-up-chance`, `--random-start` |
| curriculum | `--curriculum-thresholds`, `--curriculum-min-lesson`, `--curriculum-round-seconds` |
| hard stage | `--no-hard-stage`, `--hard-stage-threshold`, `--hard-stage-min-lesson`, `--hard-stage-max-lesson`, `--hard-stage-round-seconds` |
| self-play | `--no-self-play`, `--self-play-share`, `--self-play-latest-share`, `--snapshot-interval`, `--pool-size`, `--snapshot-dqn-epsilon` |
| logging | `--log-interval`, `--eval-interval`, `--eval-matches`, `--eval-opponents`, `--final-eval-matches`, `--final-eval-opponents`, `--final-eval-baselines`, `--no-final-eval-best`, `--checkpoint-interval` |

A run writes `rl/runs/<run-name>/`:

| File | Content |
|---|---|
| `config.json` | every setting, package versions and the git commit |
| `train.log` | progress lines (steps/s, stage, return, win rate, damage, losses), curriculum and snapshot events, evaluation results |
| `progress.csv` | the same progress, one row per log line, readable while training runs: steps/s, stage, rolling return / win rate / damage / play style, losses |
| `tb/` | TensorBoard (see below) |
| `checkpoints/` | `best.pt` (best evaluation score), `latest.pt`, `step_<n>.pt` every 500k steps, `final.pt` |
| `eval/` | `eval_step_<n>.json`, one per evaluation (every 250k steps, plus one at the last step), and `eval_history.csv` (one row per evaluation: score, match and round win rate per opponent) |
| `final_eval/` | `eval_results.json`, `eval_results.csv` and `eval_report.md`: the final and best agent and the random and CPU baselines, against every scripted opponent |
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
| `eval/<opponent>/*`, `final_eval/*` | evaluation results against the scripted opponents, time-out draws and double K.O.s |
| `time/*` | steps per second, elapsed minutes |

## Hyperparameter search

`hpsearch.py` tunes the algorithm settings (the fields of `Args`) with a **random search**, keeping the training
procedure unchanged: the same curriculum, hard stage, self-play, seed and evaluation.

```powershell
python rl/hpsearch.py --algo ppo --trials 10 --parallel 1
python rl/hpsearch.py --algo dqn --trials 14 --parallel 2
```

- **A trial is the first part of a full run.** Each trial runs `train.py --total-steps 2000000 --stop-at-step
  750000`: it trains 750k steps (`--trial-steps`) while the learning-rate annealing (PPO) and the ε schedule (DQN)
  follow the 2M-step run, so a trial is exactly the start of the full run with those settings. With the current
  defaults PPO reaches self-play by about 340k steps and DQN by about 670k (with the previous ones 390k and 710k), so
  a trial includes some self-play.
- **Trial 0 is the current defaults**, so every search shows whether tuning helped. (In the 8 Dec searches these
  were the previous defaults; the best settings found are the defaults now, so the same command would make a new
  plan, which `hpsearch.py` refuses to mix with the old one: use `--name` for a new search.) The other trials are
  sampled from the spaces below with `--seed` (the same plan every time); every trial trains with the same seed.
- **Objective:** the trained agent's mean return per match against all 8 scripted opponents, 10 seeded matches each
  (the same matches for every trial). The score (match win rate) saturates once an agent wins everything; the return
  still separates agents by the damage they deal and take, so a K.O. beats a win on time.
- `--parallel` trials run at once. A PPO trial uses 8 env processes, a DQN trial one process (`--threads` torch threads
  each). A failed trial is run again once (`--retries`). Restarting the same command continues a search.

| PPO setting | Values | DQN setting | Values |
|---|---|---|---|
| `learning_rate` | 1e-4 – 1e-3 (log) | `learning_rate` | 5e-5 – 1e-3 (log) |
| `num_steps` (per env) | 256, 640, 1280 | `buffer_size` | 50k, 100k, 200k, 500k |
| minibatch size (sets `num_minibatches`) | 256, 512, 1024 | `batch_size` | 64, 128, 256 |
| `update_epochs` | 3, 4, 6, 10 | `gamma` | 0.98, 0.99, 0.995 |
| `ent_coef` | 1e-3 – 3e-2 (log) | `target_network_frequency` | 250, 500, 1000, 2000 |
| `gamma` | 0.98, 0.99, 0.995 | `train_frequency` | 2, 4, 8 |
| `gae_lambda` | 0.9, 0.95, 0.98 | `exploration_fraction` | 0.1 – 0.5 |
| `clip_coef` | 0.1, 0.2, 0.3 | `end_e` | 0.01, 0.05, 0.1 |
| `hidden_size` | 128, 256, 512 | `hidden_sizes` (Q-network layers) | 120,84 · 256,256 · 512,256 |

A search writes `rl/runs/hpsearch_<algo>/`:

| File | Content |
|---|---|
| `trial_<nn>/` | each trial's full `train.py` run: `train.log`, `progress.csv`, `tb/`, `eval/`, `final_eval/`, `console.log` |
| `plan.json` | the search spaces and every trial's settings |
| `trials.csv` | one row per finished trial: settings, objective, score, win rates, K.O. share, return per opponent |
| `report.md` | the trials ranked by objective, the best settings, and the `train.py` command for the full run |
| `tb/` | TensorBoard **HParams** tab (every trial's settings against its results) and `search/objective` |
| `search.log` | trials started, finished and failed |

The best settings are then trained for the full 2M steps with the usual command plus their `--set` values (the last
lines of `report.md`).

## Evaluation

```powershell
python rl/evaluate.py --checkpoint rl/runs/ppo_v2_tuned/checkpoints/final.pt --checkpoint rl/runs/dqn_v2_tuned/checkpoints/final.pt --baseline random --baseline cpu --matches 100
```

Every policy plays the same seeded full matches (first to 2 rounds, 100 s rounds, real spawn points) against each
opponent, in a gymnasium vector env (each opponent gets exactly `--matches` matches). The report (`eval_report.md`,
`eval_results.json`, `eval_results.csv`, TensorBoard) gives:

- **results:** match win rate with a 95% Wilson interval, round win rate, damage dealt and taken per round, share of
  wins by K.O., round length, return, and draws split into time-outs and double K.O.s
- **play style:** attacks per round, whiff rate, hits vs blocked, share of lows, blocks, counter hits, follow-up use
  after a hit and after a block
- **score:** the mean match win rate against `cpu`, `cpu_random`, `dummy_block` and `cpu_punisher`. Training uses
  it to pick `best.pt`: the first evaluation with the highest score, so once the score reaches its maximum (1.01:
  every match won, plus a small bonus for round wins), later and better checkpoints don't replace it. (`cpu_punisher`
  joined the score after the v2 runs, so their scores aren't comparable.)

| Option | Use |
|---|---|
| `--baseline random/idle/cpu` | compare with a random player, one that never acts, or the scripted CPU playing the agent's side |
| `--deterministic yes/no` | by default PPO samples its policy and DQN is greedy; `no` gives DQN 5% random actions |
| `--opponents`, `--matches`, `--seed`, `--out` | which opponents, how many matches each, the seed, the output folder |

Agents are compared by evaluating each against the same scripted opponents (several `--checkpoint`s in one call
play the same seeded matches); they never play each other. There is no PPO vs DQN head-to-head tool: the
agent-vs-agent round robin in `SELFPLAY_SMOKE_TEST_REPORT.md` (v2) came from code that was removed afterwards.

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

  All 74 logs with these numbers reproduce **exactly** (checked 8 Dec 2026). A log with an unknown hash is replayed
  with the current asset and counted if it matches; the 2 logs from before the freeze (follow-up recovery 30) are skipped.
- Training and evaluation read `Assets/Data/Character/Myrmillo/Myrmillo.asset` at start-up, so they follow edits
  made in Unity. The v2, v2-hard and tuned agents trained with the current numbers (low stab 3); the v1 agents with
  the freeze numbers.
- The test `asset_matches_builtin_data` checks that `MYRMILLO` equals the asset. If you change the asset again:
  update `MYRMILLO` (keep the old one as a new `MYRMILLO_..._V*`), record a match in Unity, add its `dataHash` to
  `DATA_BY_HASH`, and run `python rl/tests/parity.py`.

## Current agents

| Model file | Agent | Trained |
|---|---|---|
| `fighter_ppo.onnx` | **PPO tuned**, `runs/ppo_v2_tuned/checkpoints/final.pt` (step 1,996,800) | 2M steps with the tuned settings (the current defaults): curriculum, hard stage, self-play |
| `fighter_dqn.onnx` | **DQN tuned**, `runs/dqn_v2_tuned/checkpoints/final.pt` (step 2,000,000) | the same |
| `fighter_ppo_v1.onnx` | PPO v1, `runs/smoke_cleanrl_ppo/checkpoints/final.pt` | 594k steps, no self-play |
| `fighter_dqn_v1.onnx` | DQN v1, `runs/smoke_cleanrl_dqn/checkpoints/step_100000.pt` | 100k steps, no self-play |

Earlier agents in `fighter_ppo.onnx` / `fighter_dqn.onnx`: the v2 agents (`ppo_selfplay_v2`, `dqn_selfplay_v2`)
until 6 Dec, in git at commit `d0f61763`, and the v2-hard agents (`ppo_v2_hard`, `dqn_v2_hard`) from 6 to 8 Dec. Any
of them can be exported again from its checkpoint. One seed per run, so none of these are final results.

### The tuned agents (`ppo_v2_tuned`, `dqn_v2_tuned`, 8 Dec)

**Hyperparameter search** ([above](#hyperparameter-search)): 750k-step trials, objective = mean return per match
against the 8 scripted opponents. Trial 0 was the settings of the time (the v2-hard runs').

| | PPO search | DQN search |
|---|---|---|
| Trials | 10 | 14 |
| Previous settings (trial 0) | +3.389 | +1.417 |
| Best | trial 02: **+3.720** | trial 12: **+2.873** |
| Range | +2.90 to +3.72 | −2.50 to +2.87 |
| Results | `runs/hpsearch_ppo/report.md` | `runs/hpsearch_dqn/report.md` |

PPO is robust to its settings: every trial won nearly everything, and the best beat the previous settings by about
0.3, close to the evaluation noise. DQN is very sensitive: the good trials train less often (every 8 steps, batches
of 256) and explore longer or keep a higher final ε; every trial that trained every 2 steps scored below 0.

The best settings are now the defaults in `agents/cleanrl_ppo.py` and `agents/cleanrl_dqn.py`:

| PPO setting | Tuned (now default) | Before | DQN setting | Tuned (now default) | Before |
|---|---|---|---|---|---|
| `learning_rate` | 6.73e-4 | 3e-4 | `learning_rate` | 5.11e-5 | 2.5e-4 |
| `num_steps` / minibatch | 640 / 256 | 1280 / 512 | `buffer_size` / `batch_size` | 100k / 256 | 200k / 128 |
| `update_epochs` | 4 | 3 | `train_frequency` | 8 | 4 |
| `ent_coef` | 6.48e-3 | 5e-3 | `target_network_frequency` | 500 | 1000 |
| `gamma` / `gae_lambda` | 0.98 / 0.9 | 0.99 / 0.95 | `exploration_fraction` / `end_e` | 0.434 / 0.1 | 0.25 / 0.05 |
| `clip_coef` / `hidden_size` | 0.3 / 512 | 0.2 / 256 | `gamma` / `hidden_sizes` | 0.99 / 120,84 | unchanged |

**Curriculum.** Every stage passed on its threshold (the hard stage never needed its 1500-round limit):

| Stage change | PPO tuned | DQN tuned | PPO v2-hard | DQN v2-hard |
|---|---|---|---|---|
| 0 → 1 (dummies) | 103k | 124k | 121k | 81k |
| 1 → 2 (random CPU) | 175k | 393k | 233k | 424k |
| 2 → 3 (hard CPUs) | 246k | 488k | 307k | 578k |
| 3 → 4 (self-play) | 342k | 672k | 392k | 707k |

**Evaluations every 250k steps** (score, 10 matches per opponent; `eval/eval_history.csv`):

| Step | 250k | 500k | 750k | 1M | 1.25M | 1.5M | 1.75M | 2M |
|---|---|---|---|---|---|---|---|---|
| PPO tuned | 0.98 | 0.96 | 1.01 | 1.01 | 1.01 | 1.01 | 1.01 | 1.01 |
| DQN tuned | 0.61 | 0.91 | 0.76 | 1.01 | 0.98 | 1.01 | 1.01 | 1.01 |
| PPO v2-hard | 0.73 | 0.98 | 1.01 | 1.01 | 1.01 | 1.01 | 1.01 | 1.01 |
| DQN v2-hard | 0.66 | 0.88 | 0.76 | 1.01 | 0.58 | 0.83 | 0.96 | 1.01 |

**Final evaluation** (20 matches per opponent, `final_eval/eval_report.md`; mean return = the search objective):

| Policy | Train time | Score | Match win | Round win | K.O. share of wins | Mean return | vs `cpu_punisher` |
|---|---|---|---|---|---|---|---|
| **PPO tuned, final** | 65 min | 1.010 | 100% | **100%** | 100% | **3.77** | 100%, takes **8** dmg/round |
| PPO tuned, best (753k) | | 0.997 | 99% | 97% | | 3.54 | 95% |
| **DQN tuned, final** | 80 min | **1.010** | **100%** | **100%** | **88%** | **3.63** | **100%**, takes **13** dmg/round |
| DQN tuned, best (1.0M) | | 0.972 | 86% | 85% | | 2.82 | 85% |
| PPO v2-hard, final | 74 min | 1.010 | 100% | 99% | 100% | 3.63 | 100%, takes 27 dmg/round |
| DQN v2-hard, final | 90 min | 0.997 | 99% | 94% | 62% | 3.02 | 95%, takes 54 dmg/round |
| baseline: random | | 0.366 | 32% | 31% | | | 0% |
| baseline: scripted CPU | | 0.303 | 42% | 45% | | | 10% |

- **PPO tuned** moves through the curriculum faster than v2-hard, scored 0.98 at its first evaluation (v2-hard 0.73)
  and held the maximum from 750k steps on. It attacks all the time, mostly lows, almost never blocks, and K.O.s
  every opponent (about 9 s a round). Against the punisher it takes 8 damage a round instead of 27, lands about
  half its attacks clean instead of a third, and wins rounds in 10 s instead of 21 s.
- **DQN tuned** wins every round against all 8 opponents and K.O.s all of them except `dummy_block`, which it still
  beats only on time (2 attacks and 1.6 damage per round). It blocks and counters more than PPO. Its evaluations
  still swung during self-play (0% against `dummy_attack` at 1M and 1.5M steps) before holding the maximum from
  1.75M on.
- **Use `final.pt`.** Both `best.pt` files are earlier checkpoints that reached the maximum score first and are
  worse in the final evaluation; DQN's loses every match against `dummy_attack`.
- **In Unity** (`NeuralOpponentChecks.RunAllBatch`, 8 Dec): both networks match PyTorch to within 7e-6 on 64
  observations each and beat the scripted CPU 2–0 in the play test, and the tuned DQN K.O.s a player who stands
  still (the v2-hard DQN dealt 74 damage in a whole match and won on time).

### Earlier agents

- **v2-hard** (`ppo_v2_hard`, `dqn_v2_hard`, 6 Dec): the same procedure with the previous settings (results in the
  tables above). PPO already won everything; DQN beat the scripted opponents but stopped walking in during
  self-play, so it won on time against the dummies, and its score swung from 0.58 to 1.01 between evaluations.
- **v2** (`ppo_selfplay_v2`, `dqn_selfplay_v2`): no hard stage, previous settings, DQN for 1.5M steps. Both beat every
  scripted opponent and both v1 agents in 100% of matches (`SELFPLAY_SMOKE_TEST_REPORT.md`).
- **v1** (`smoke_cleanrl_ppo`, `smoke_cleanrl_dqn`): short runs without self-play (`SMOKE_TEST_REPORT.md`).

## Limitations

- **DQN can stop walking in.** Once self-play starts, most of its opponents come to it, so its Q-values for walking
  toward the opponent and for attacking out of range end up nearly equal (about 0.005 apart, out of about 1.2, in
  `dqn_v2_hard`). Its greedy choice between them is then nearly arbitrary, and most of the 18 actions include an
  attack, which roots the fighter in place. With γ 0.99 per decision, the extra reward of a K.O. over a win on time
  (paid at the end of a 1500-decision round) is invisible to it. `dqn_v2_hard` swung at the air against the dummies
  and against a player who stands still; the tuned settings (slower learning rate, longer exploration, higher final
  ε) fixed that against every opponent except the block dummy. PPO, learning on-policy with GAE, walks in against
  every opponent. Other possible fixes: more dummy rounds in self-play, n-step returns, a small time cost or approach
  reward, or masking unavailable actions in DQN's argmax.
- **The scripted opponents no longer separate the agents.** Both tuned agents hold the maximum score from 750k
  (PPO) and 1.75M (DQN) steps on, which is why the search uses the mean return instead. The hard CPUs are beaten
  too; PPO beats the punisher partly on chip damage (a blocked low stab still costs 1 health and is even on block).
- **`best.pt` stops improving at the maximum score**, so it is often not the best checkpoint (see above).
- **No league play.** Self-play only uses the agent's own snapshots, and agents never fight other agents in training
  or evaluation, which is why PPO never had to learn to deal with blocking.
- **One seed per run.** The search compared every trial on one seed and 80 evaluation matches, so close trials (most
  of the PPO ones) aren't reliably ranked, and its 750k-step trials can miss settings that only pay off later in
  self-play.
