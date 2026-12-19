# Smoke test report: CleanRL PPO and DQN on the fighting game

> **Historical report.** It describes the code as it was on that date. Since then the Unity ML-Agents path (`FighterAgent.cs`) and the agent-vs-agent evaluation (reference agents, head-to-head round robin) have been removed. Agents are evaluated against the scripted opponents (`evaluate.py`) and, since 17 Dec 2026, against each other with a new tool, `head_to_head.py`. The current state is in [README.md](README.md).

28 Nov 2026. One seed per algorithm, short runs (PPO 594k steps, DQN 300k steps, about 11–12 minutes each on CPU).
This was a check that the pipeline works end to end. It is not a final result.

## Verdict

The whole pipeline works: simulator → gymnasium env → CleanRL PPO / DQN → TensorBoard → checkpoints → evaluation
report. Both algorithms learn, and both pass all three curriculum stages within about 220k steps.

- **PPO** wins every evaluation match against all 6 opponents.
- **DQN** beats every opponent that attacks, but it never attacks a passive opponent. Its matches against the idle and
  blocking dummies all end in time-out draws.

The scripted CPU is too weak to separate good policies from bad ones: a uniformly random policy beats it in 85% of
matches.

## What was checked

| Check | Result |
|---|---|
| Unit tests (`python rl/tests/run_tests.py`) | 16/16 pass: frame data, blocking, follow-up, knockdown, walls, timer, env API, reward = damage, determinism, PPO masking, short training + checkpoint reload for both algorithms |
| Simulator = Unity game (`python rl/tests/parity.py`) | 5/5 recorded Unity matches replay **exactly**: 279 hits and blocks (tick, move, result, damage) plus every round result. 2 logs made with older character data are skipped |
| gymnasium `check_env` | passes |
| Training runs | both finished with no errors and wrote `train.log`, TensorBoard events, checkpoints and the final report |

## Training

| | CleanRL PPO | CleanRL DQN |
|---|---|---|
| Steps | 593,920 (8 envs, 58 updates of 10,240) | 300,000 (1 env, as in CleanRL) |
| Wall time | 11.8 min (~1,200 steps/s with both runs in parallel) | 11.2 min |
| Stage 0 → 1 (beats the idle dummy) | step 82,664 | step 51,308 |
| Stage 1 → 2 (beats the block/attack dummy) | step 207,264 | step 216,362 |
| Periodic eval score (match win vs CPU) | 0.93 → 1.01 → 1.01 | 1.01 → 0.93 → 1.01 |

## Final evaluation

20 full matches per opponent: first to 2 rounds, 100 s rounds, real spawn points, seed 2024.
Match win rate; with 20 matches, 100% has a 95% interval of 84–100%.

| Opponent | PPO (final) | DQN (final) | Random baseline | Scripted CPU baseline |
|---|---|---|---|---|
| idle dummy | **100%** | 0% (all draws) | 15% | 100% |
| blocking dummy | **100%** | 0% (all draws) | 15% | 100% |
| attacking dummy | **100%** | **100%** | 40% | 45% |
| scripted CPU | **100%** | **100%** | 85% | 50% |
| random-style CPU | **100%** | **100%** | 100% | 85% |
| random | **100%** | **100%** | 75% | 80% |
| **Mean** | **100%** | 67% | 55% | 77% |

Damage per round against the scripted CPU: PPO deals 100 and takes 16.8; DQN deals 100 and takes 14.8. Rounds are
won by KO in 8–13 s.

### How they play

| | PPO | DQN |
|---|---|---|
| Style | Rushes in and attacks, ~16 attacks per round | Waits, then counter-attacks: ~5 counter hits per round vs the CPU |
| Low attacks | ~57% | ~90% |
| Blocks | none (0 per round) | almost none (0.7–0.8 per round) |
| Follow-up after a hit / after a block | 80–88% / 35–49% | 12–32% / 0% |
| vs blocking dummy | wins by chip damage (27.6 s rounds) | never attacks |

## Findings

1. **The scripted CPU is not a meaningful bar.** The random policy beats it in 85% of matches, and the CPU only goes
   50/50 against itself. "Beats the CPU 100%" says little about real strength. The agents need stronger evaluation
   opponents: self-play snapshots, a stronger scripted AI, or human players in Unity.
2. **Neither agent learned to block.** Nothing in the curriculum punishes attacking all the time, so blocking never
   pays off. PPO still uses the unsafe follow-up after a block 35–49% of the time (the heavy slash has 20 recovery
   ticks), because no opponent punishes it.
3. **DQN forgot how to beat passive opponents.** It beat the blocking dummy at 100k and 200k steps. Once the
   curriculum switched to the CPU, which always walks in, DQN learned to wait and punish, and then stood still
   against opponents that never approach. The last curriculum stage revisits earlier opponents only 10% of the time.
4. **The best-checkpoint score can't see that problem.** It only averages the two CPU opponents, so DQN's `best.pt`
   is the checkpoint that draws against both dummies.
5. **Random starts were needed to learn at all.** From the fixed spawn points a random policy never reaches the idle
   dummy (0 reward in 40k steps). Starting half of the training rounds from random positions (`--random-start 0.5`)
   fixed this without reward shaping. Evaluation always uses the real spawn points.

## Suggested next steps

1. Score checkpoints on all opponents, using the worst match win rate rather than the CPU mean. This is a small
   change in `agents/evaluation.py`.
2. Keep earlier opponents in the final stage (for example 30% dummies) so passive opponents aren't forgotten.
3. Add self-play as a final curriculum stage, then evaluate against past snapshots, not only the scripted CPU.
4. Run longer (3–5M steps) with 3+ seeds per algorithm, and report the mean and spread across seeds.
5. Export the PPO policy to ONNX for ML-Agents so it can be played against in Unity.

## Files

| | |
|---|---|
| Training logs | `rl/runs/smoke_cleanrl_ppo/train.log`, `rl/runs/smoke_cleanrl_dqn/train.log` |
| Full evaluation reports | `rl/runs/smoke_cleanrl_*/final_eval/eval_report.md` (+ `eval_results.json`) |
| TensorBoard | `python rl/tensorboard_launch.py --logdir rl/runs`, filter runs by `cleanrl` |
| Checkpoints | `rl/runs/smoke_cleanrl_*/checkpoints/` (`best.pt`, `final.pt`, `step_*.pt`) |
| Earlier runs | `rl/runs/custom_smoke_*`: the first hand-written PPO/DQN, replaced by CleanRL. Their reports remain; their checkpoints no longer load |
