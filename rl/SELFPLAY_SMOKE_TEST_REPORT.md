# Smoke test report v2: CleanRL PPO and DQN with self-play

> **Historical report.** It describes the code as it was on that date. Since then the Unity ML-Agents path (`FighterAgent.cs`) and the agent-vs-agent evaluation (reference agents, head-to-head round robin) have been removed. Agents are evaluated against the scripted opponents (`evaluate.py`) and, since 17 Dec 2026, against each other with a new tool, `head_to_head.py`. The current state is in [README.md](README.md).

1 Dec 2026. One seed per algorithm: PPO 2M steps, DQN 1.5M steps, about 2 h 22 min each, run side by side (PPO updates on CUDA, DQN on the CPU, which is 2.3× faster for its small batches).
This checks that the new MDP, the counter-attacking dummy and self-play work end to end. It is not a final result.

## What changed since v1

| | v1 (`SMOKE_TEST_REPORT.md`) | v2 (this run) |
|---|---|---|
| Draw by time-out | 0 | **−0.5** |
| Double K.O. | 0 | **0** |
| Block dummy | only blocks | blocks, then **attacks back**: 50% after a blocked attack, **100% after a blocked follow-up** (the heavy slash is −12 on block, so the stab punishes it) |
| Curriculum | idle → block/attack dummy → random CPU | same, then **stage 3: self-play** |
| Evaluation | scripted opponents | scripted opponents + **fixed reference agents** (the v1 agents in the Unity game) + agent-vs-agent round robin |

The same change is in the Unity C# (`TrainingDummy.cs`, `FighterAgent.cs`). It has **not been compiled** yet, because the Editor was open.

## Verdict

- **The pipeline works:** gymnasium env → CleanRL PPO / DQN → curriculum → self-play pool → TensorBoard → checkpoints
  → evaluation reports. Both runs finished with no errors.
- **Self-play works.** Both agents reached stage 3. Against the newest snapshot they win about 50%, as expected.
  Against older snapshots they win about 69%, so each version beats the previous ones.
- **Both v2 agents beat everything scripted (100%) and both v1 agents (100%).**
- **DQN v2 is the strongest agent: it beats PPO v2 in 40 of 40 matches.** PPO v2 **never blocks** (0 blocks per
  round), and DQN v2 blocks its attacks and punishes. PPO self-play cannot find this weakness, because its snapshots
  never block either.
- **The counter-attacking dummy matters.** The v1 agents now lose to it (PPO v1 2%, DQN v1 0%), because it punishes
  their unsafe follow-ups. The v2 agents beat it 100%.
- No time-out draws or double K.O.s in any evaluation. During PPO training the draw rate went from 94% to 6.5%, and
  for DQN from 86% to 0.2%.

## What was checked

| Check | Result |
|---|---|
| Unit tests (`python rl/tests/run_tests.py`) | **19/20.** The 4 new tests pass: draw rewards, the dummy counters a blocked follow-up, the self-play opponent sees its own side, stage 3 uses the snapshot pool. **`asset_matches_builtin_data` fails** because `Myrmillo.asset` has your uncommitted low stab damage change (4 → 3). Training reads the asset, so it trained with 3. **Update:** low stab 3 is now the official value; `MYRMILLO` matches the asset and all **20/20** tests pass |
| Simulator = Unity (parity) | 19/19 logs reproduce, using the built-in character data (the data those logs were recorded with) |
| Training runs | both finished; `train.log`, TensorBoard, checkpoints, `summary.json`, `final_eval/eval_report.md` written |

## Training

| | CleanRL PPO | CleanRL DQN |
|---|---|---|
| Steps / time | 2,000,000 / 142.7 min (≈ 234 steps/s, 8 async envs) | 1,500,000 / 141.6 min (≈ 470 steps/s alone, ≈ 160 while PPO ran) |
| Stage 0 → 1 (idle → dummies) | 120,880 | 78,180 |
| Stage 1 → 2 (→ random CPU) | 233,448 | 299,236 |
| Stage 2 → 3 (**self-play starts**) | 306,904 | 440,080 |
| Snapshots added (pool kept 10) | 34 | 22 |
| Self-play win rate vs newest snapshot (last 20%) | 44% | 55% |
| Self-play win rate vs older snapshot (last 20%) | 68% | 69% |
| Training draw rate, start → end | 94% → 6.5% | 86% → 0.2% |
| `best.pt` | step 1,003,520 | step 1,000,000 |

DQN forgot the dummies for a while after self-play started: at 500k and 750k steps it won 0% against both dummies.
It recovered by 1M steps. The 30% of stage-3 rounds against scripted opponents did their job, but slowly.

## Head-to-head round robin

`eval_reports/selfplay_v2_round_robin/eval_report.md`: 40 matches per pair, full matches (first to 2 rounds,
100 s rounds). Win rates are for the row agent. All agents play with a little randomness (PPO samples, DQN ε = 0.05),
so the 40 matches differ.

| row vs column | cpu | cpu_random | dummy_block | ppo_v2 | dqn_v2 | ppo_v1 | dqn_v1 | **score** |
|---|---|---|---|---|---|---|---|---|
| **dqn_v2** (1.5M) | 100% | 100% | 100% | **100%** | 48% | 100% | 100% | **0.93** |
| **ppo_v2** (2M) | 100% | 100% | 100% | 52% | **0%** | 100% | 100% | 0.80 |
| ppo_v1 (594k) | 100% | 100% | 2% | 0% | 0% | 45% | 78% | 0.47 |
| dqn_v1 (100k) | 80% | 98% | 0% | 0% | 0% | 38% | 52% | 0.39 |

The mirror matches (ppo_v2 vs ppo_v2 52%, dqn_v2 vs dqn_v2 48%) are close to 50%, which means the evaluation is fair.

### Play style

| | attacks/rd | blocks/rd (vs CPU) | low share | follow-up after a hit | follow-up after a block (vs CPU) |
|---|---|---|---|---|---|
| ppo_v2 | 25 | **0.0** | 69% | 99% | 15% |
| dqn_v2 | 15 | **13.1** | 22% | 95% | 68% |

- **PPO v2** is all offence: it attacks constantly, mostly low, and never blocks. Against DQN v2 only 35% of its
  attacks hit (the rest are blocked), and it deals 42 damage per round while taking 99.
- **DQN v2** blocks and punishes. It also throws the follow-up after a blocked attack most of the time (68% vs the
  CPU, 96% vs the block dummy). That is unsafe: the block dummy now punishes it. DQN still wins, because it is ahead.
- **Greedy DQN v2 against the block dummy** (in its final evaluation, ε = 0) wins every round **on time**: it gets
  ahead on health, then the same loop repeats until the timer runs out. With ε = 0.05 it wins by K.O. in about 18 s.

## Caveats

- One seed per algorithm, and PPO trained for 2M steps against 1.5M for DQN. "DQN beats PPO" is one sample, not a
  general result.
- `final_eval` matches between a greedy DQN and a greedy DQN (dqn_v2 vs dqn_v1) are identical every time. A 100%
  there is one match repeated 20 times, so its confidence interval is not real. The round robin above uses ε = 0.05
  to avoid this (new option: `evaluate.py --vs-epsilon`).
- The scripted CPU is still too weak to tell good agents apart: every v2 agent beats it 100%. The reference agents and
  the round robin are what separate them now.

## Where everything is

| | Path |
|---|---|
| PPO run | `rl/runs/ppo_selfplay_v2/` (`train.log`, `tb/`, `checkpoints/`, `final_eval/eval_report.md`) |
| DQN run | `rl/runs/dqn_selfplay_v2/` (same layout) |
| Round robin | `rl/eval_reports/selfplay_v2_round_robin/` (`eval_report.md`, `tb/`) |
| TensorBoard | `tensorboard --logdir rl/runs` → `self_play/*`, `rollout_by_opponent/self_latest`, `self_past`, `eval/agent:*`, `*/time_draws_per_match`, `*/double_kos_per_match` |

Commands to reproduce:

```
python rl/train.py --algo ppo --total-steps 2000000 --run-name ppo_selfplay_v2 --async-envs --eval-interval 250000 --eval-matches 10 --final-eval-matches 20
python rl/train.py --algo dqn --total-steps 1500000 --run-name dqn_selfplay_v2 --device cpu --eval-interval 250000 --eval-matches 10 --final-eval-matches 20
python rl/evaluate.py --checkpoint <ppo_v2 final.pt> --checkpoint <dqn_v2 final.pt> --opponents cpu,cpu_random,dummy_block \
    --vs ppo_v2=<...> --vs dqn_v2=<...> --vs ppo_v1=<...> --vs dqn_v1=<...> --vs-epsilon 0.05 --deterministic no --matches 40
```

## Next steps

1. **League training:** let PPO train against DQN snapshots as well, so it has to learn to deal with blocking (and to
   block itself).
2. Penalise or mask the follow-up after a blocked attack, or just let the counter-attacking dummy teach it longer.
   DQN still does it 68% of the time.
3. Export the v2 agents to ONNX for the Unity game and play test them there (after compiling the C# changes).
4. More seeds and equal step counts before comparing PPO and DQN.
