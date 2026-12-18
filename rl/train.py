"""Train a PPO or DQN agent (CleanRL implementations) on the fighting game (Python simulator, gymnasium envs).

    conda activate mlagents
    python rl/train.py --algo ppo --total-steps 3000000 --run-name ppo_v1
    python rl/train.py --algo dqn --total-steps 3000000 --run-name dqn_v1
    tensorboard --logdir rl/runs

Everything for a run goes to rl/runs/<run-name>/:
    config.json        all settings (algorithm, environment, curriculum, versions, git commit)
    train.log          progress log (also printed)
    progress.csv       one row per log line: steps/s, stage, rolling return / win rate / damage, losses
    tb/                TensorBoard: charts/*, losses/* (CleanRL), rollout/*, curriculum/*, self_play/*, eval/*, time/*
    checkpoints/       latest.pt, best.pt (best evaluation score), step_<n>.pt, final.pt
    eval/              eval_step_<n>.json for every evaluation, eval_history.csv (one row per evaluation)
    final_eval/        eval_results.json / .csv + eval_report.md after training (agent and baselines)

The envs are gymnasium envs (gymnasium.make("FightingGame-v0") / "FightingGameFlat-v0" for DQN, wrapped in
RecordEpisodeStatistics) in gymnasium vector envs; see fightenv/vector.py. Evaluation runs in a vector env too.

Hyperparameters are the fields of Args in agents/cleanrl_ppo.py / agents/cleanrl_dqn.py (CleanRL names) and can be
changed with --set, e.g. --set learning_rate=1e-4 --set ent_coef=0.01.

Curriculum: 0 idle dummy -> 1 attack dummy -> 2 block (counter-attacking) dummy -> 3 random-style CPU -> 4 hard CPUs
(punisher, fast random CPU, random CPU; --no-hard-stage leaves it out) -> 5 self-play: most rounds against frozen
snapshots of the agent itself (agents/selfplay.py), the rest against the scripted opponents.
(Runs before 18 Dec 2026 had the attack and block dummies in one stage: their stage numbers are one lower from 2 on.)
An agent never plays another trained agent (PPO vs DQN, or an earlier version), in training or in evaluation:
evaluations use the scripted opponents only.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict

RL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RL_DIR))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.tensorboard import SummaryWriter  # noqa: E402

from agents import CONFIGS, TRAINERS  # noqa: E402
from agents.common import CsvLog, Curriculum, resolve_device, save_json, setup_logger  # noqa: E402
from agents.evaluation import (BASELINES, EVAL_OPPONENTS, evaluate_policy, log_to_tensorboard,  # noqa: E402
                               write_report)
from agents.selfplay import SelfPlayPool  # noqa: E402
from fightenv import OPPONENTS  # noqa: E402
from fightenv.env import STAGE_HARD  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", choices=sorted(TRAINERS), required=True)
    p.add_argument("--total-steps", type=int, default=None,
                   help="environment steps (decisions), all envs together (= CleanRL total_timesteps)")
    p.add_argument("--num-envs", type=int, default=None)
    p.add_argument("--run-name", default=None)
    p.add_argument("--runs-dir", default=str(RL_DIR / "runs"))
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", default="auto", help="auto / cpu / cuda")
    p.add_argument("--async-envs", action="store_true", help="run the envs in subprocesses (faster with many envs)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override an algorithm setting")
    p.add_argument("--stop-at-step", type=int, default=0,
                   help="end training after this many steps while the schedules (learning-rate annealing, epsilon) "
                        "still follow --total-steps: the first part of a full run (hpsearch.py trials). 0 = off")
    # environment / MDP
    p.add_argument("--opponent", default="curriculum", choices=OPPONENTS)
    p.add_argument("--round-seconds", type=float, default=100.0, help="round length when not using the curriculum")
    p.add_argument("--decision-period", type=int, default=4)
    p.add_argument("--move-set", default="three", choices=("one", "three"))
    p.add_argument("--no-profile", action="store_true", help="opponent-profile observations are always 0")
    p.add_argument("--agent-side", default="p1", choices=("p1", "p2", "random"))
    p.add_argument("--knockdown-bonus", type=float, default=0.0)
    p.add_argument("--timeout-draw-reward", type=float, default=-0.5, help="round drawn by time-out (same health)")
    p.add_argument("--double-ko-reward", type=float, default=0.0, help="round drawn by a double K.O.")
    p.add_argument("--unblocked-hit-penalty", type=float, default=1.5,
                   help="factor on the damage-taken penalty for unblocked hits, in training and in this run's "
                        "evaluations (1 = the reward before 17 Dec 2026)")
    p.add_argument("--dummy-counter-chance", type=float, default=0.5,
                   help="block dummy: chance to attack back after blocking an attack")
    p.add_argument("--dummy-counter-follow-up-chance", type=float, default=1.0,
                   help="block dummy: chance to attack back after blocking a follow-up")
    p.add_argument("--random-start", type=float, default=0.5,
                   help="chance a training round starts from random positions (evaluation always uses the spawns)")
    # curriculum (stages 0-3: idle dummy, attack dummy, block dummy, random CPU; the hard stage and self-play follow)
    p.add_argument("--curriculum-thresholds", default="1.5,0.8,0.8,1.0",
                   help="smoothed reward to leave stage 0, 1, 2, 3 "
                        "(the fourth one starts the hard stage, or self-play with --no-hard-stage)")
    p.add_argument("--curriculum-min-lesson", default="200,500,500,500", help="episodes per lesson before it can end")
    p.add_argument("--curriculum-max-lesson", default="0,0,0,0",
                   help="episodes after which stage 0, 1, 2, 3 ends even below its threshold (0 = no limit)")
    p.add_argument("--curriculum-round-seconds", default="30,45,45,100,100",
                   help="round length in stage 0, 1, 2, 3 and self-play")
    # hard stage (curriculum stage 4)
    p.add_argument("--no-hard-stage", action="store_true", help="no hard-CPU stage: self-play is stage 4")
    p.add_argument("--hard-stage-threshold", type=float, default=1.0, help="smoothed reward to leave the hard stage")
    p.add_argument("--hard-stage-min-lesson", type=int, default=500)
    p.add_argument("--hard-stage-max-lesson", type=int, default=1500,
                   help="episodes after which the hard stage ends even below its threshold (0 = no limit)")
    p.add_argument("--hard-stage-round-seconds", type=float, default=100.0)
    # self-play (the last curriculum stage)
    p.add_argument("--no-self-play", action="store_true", help="stop the curriculum before self-play (scripted only)")
    p.add_argument("--self-play-share", type=float, default=0.7,
                   help="self-play stage: share of rounds against snapshots")
    p.add_argument("--self-play-latest-share", type=float, default=0.5,
                   help="self-play rounds against the newest snapshot (the rest: a random older one)")
    p.add_argument("--snapshot-interval", type=int, default=50_000, help="steps between self-play snapshots")
    p.add_argument("--pool-size", type=int, default=10, help="snapshots kept")
    p.add_argument("--snapshot-dqn-epsilon", type=float, default=0.05, help="random actions of DQN snapshots")
    # logging / evaluation
    p.add_argument("--log-interval", type=int, default=10_000, help="steps between log lines (DQN)")
    p.add_argument("--eval-interval", type=int, default=250_000, help="steps between evaluations (0 = off)")
    p.add_argument("--eval-matches", type=int, default=10, help="matches per opponent in periodic evaluations")
    p.add_argument("--eval-opponents", default="dummy_block,dummy_attack,cpu,cpu_random,cpu_random_fast,cpu_punisher")
    p.add_argument("--final-eval-matches", type=int, default=50)
    p.add_argument("--final-eval-opponents", default=",".join(EVAL_OPPONENTS))
    p.add_argument("--final-eval-baselines", default="random,cpu", help="baselines in the final evaluation ('' = none)")
    p.add_argument("--no-final-eval-best", action="store_true", help="final evaluation: leave out best.pt")
    p.add_argument("--checkpoint-interval", type=int, default=500_000)
    return p.parse_args(argv)


def _parse_value(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    if v.lower() in ("none", "null"):
        return None
    return v


def build_config(args: argparse.Namespace):
    cls = CONFIGS[args.algo]
    overrides: Dict[str, Any] = {}
    if args.total_steps is not None:
        overrides["total_timesteps"] = args.total_steps
    if args.num_envs is not None:
        overrides["num_envs"] = args.num_envs
    names = {f.name for f in dataclasses.fields(cls)}
    for kv in args.set:
        k, _, v = kv.partition("=")
        if k not in names:
            raise SystemExit(f"--set {k}: unknown {args.algo} setting (choose from {sorted(names)})")
        overrides[k] = _parse_value(v)
    return cls(**overrides)


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=RL_DIR, text=True).strip()
    except Exception:
        return "unknown"


class TrainingRun:
    """Hooks the trainers call: logging, curriculum events, periodic evaluation and checkpoints."""

    def __init__(self, args: argparse.Namespace, cfg, env_kwargs: Dict[str, Any]):
        self.args = args
        self.cfg = cfg
        self.env_kwargs = env_kwargs
        name = args.run_name or f"{args.algo}_{time.strftime('%Y%m%d_%H%M%S')}"
        self.run_dir = Path(args.runs_dir) / name
        (self.run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "eval").mkdir(exist_ok=True)
        self.logger = setup_logger(self.run_dir)
        self.writer = SummaryWriter(str(self.run_dir / "tb"))
        self.device = resolve_device(args.device)
        self.async_envs = args.async_envs
        self.log_interval = args.log_interval
        floats = lambda s: [float(x) for x in s.split(",") if x]   # noqa: E731
        n = STAGE_HARD                             # scripted stages before the hard stage: idle, attack, block, CPU
        thresholds = floats(args.curriculum_thresholds)[:n]
        min_lesson = [int(x) for x in floats(args.curriculum_min_lesson)][:n]
        max_lesson = [int(x) for x in floats(args.curriculum_max_lesson)][:n]
        round_seconds = floats(args.curriculum_round_seconds)[:n + 1]
        if (len(thresholds), len(min_lesson), len(max_lesson), len(round_seconds)) != (n, n, n, n + 1):
            raise SystemExit(f"--curriculum-thresholds/-min-lesson/-max-lesson need {n} values (stages 0-{n - 1}) "
                             f"and --curriculum-round-seconds {n + 1} (stages 0-{n - 1} and self-play)")
        if not args.no_hard_stage:                 # stage 4: the hard CPUs
            thresholds.append(args.hard_stage_threshold)
            min_lesson.append(args.hard_stage_min_lesson)
            max_lesson.append(args.hard_stage_max_lesson)
            round_seconds.insert(n, args.hard_stage_round_seconds)
        self_play_stage = len(thresholds)          # 5 (4 without the hard stage)
        if args.no_self_play:
            thresholds, min_lesson, max_lesson = thresholds[:-1], min_lesson[:-1], max_lesson[:-1]
        self.curriculum = Curriculum(thresholds=thresholds, min_lesson_length=min_lesson,
                                     max_lesson_length=max_lesson, round_seconds=round_seconds,
                                     enabled=args.opponent == "curriculum")
        self.self_play = SelfPlayPool(args.snapshot_interval, args.pool_size, args.self_play_latest_share,
                                      args.snapshot_dqn_epsilon, start_stage=self_play_stage)
        self.next_eval = args.eval_interval if args.eval_interval > 0 else None
        self.next_ckpt = args.checkpoint_interval
        self.best_score = -1.0
        self.eval_history = []
        self.final_step = 0
        self.last_eval_step = None
        self.stop_at = args.stop_at_step
        self._last_print = 0.0
        self.progress_csv = CsvLog(self.run_dir / "progress.csv", PROGRESS_COLUMNS)
        self.eval_csv = CsvLog(self.run_dir / "eval" / "eval_history.csv")

    # ---------------------------------------------------------------- setup record
    def write_config(self) -> None:
        cfg = {
            "algo": self.args.algo, "algo_config": dataclasses.asdict(self.cfg), "env": self.env_kwargs,
            "curriculum": {"enabled": self.curriculum.enabled, "hard_stage": not self.args.no_hard_stage,
                           "thresholds": self.curriculum.thresholds,
                           "min_lesson_length": self.curriculum.min_lesson,
                           "max_lesson_length": self.curriculum.max_lesson,
                           "round_seconds": self.curriculum.round_seconds},
            "self_play": {"enabled": not self.args.no_self_play, "start_stage": self.self_play.start_stage,
                          **self.self_play.state()},
            "args": vars(self.args), "device": str(self.device), "git_commit": git_commit(),
            "versions": {"python": platform.python_version(), "torch": torch.__version__,
                         "numpy": np.__version__, "gymnasium": __import__("gymnasium").__version__},
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        save_json(self.run_dir / "config.json", cfg)
        self.writer.add_text("config", "```json\n" + json.dumps(cfg, indent=2, default=str) + "\n```", 0)

    # ---------------------------------------------------------------- hooks
    def should_stop(self, step: int) -> bool:
        """--stop-at-step reached (the trainers end their loop)."""
        return self.stop_at > 0 and step >= self.stop_at

    def log_progress(self, step: int, timer, summary: Dict[str, float], cur: Curriculum, extra: Dict[str, float]):
        sps = timer.sps(step)
        w = self.writer
        w.add_scalar("time/steps_per_second", sps, step)
        w.add_scalar("time/elapsed_minutes", timer.elapsed() / 60.0, step)
        w.add_scalar("curriculum/stage", cur.stage, step)
        w.add_scalar("curriculum/smoothed_reward", cur.smoothed(), step)
        w.add_scalar("curriculum/round_seconds", cur.round_seconds[min(cur.stage, len(cur.round_seconds) - 1)], step)
        keys = [k for k in ("td_loss", "q_values", "epsilon", "policy_loss", "value_loss", "entropy", "approx_kl",
                            "explained_variance") if k in extra]
        tail = " ".join(f"{k}={extra[k]:.4g}" for k in keys)
        self.progress_csv.write({"step": step, "minutes": round(timer.elapsed() / 60.0, 3), "sps": round(sps, 1),
                                 "stage": cur.stage, "smoothed_reward": cur.smoothed(),
                                 "stage_round_seconds": cur.round_seconds[min(cur.stage, len(cur.round_seconds) - 1)],
                                 "snapshots": self.self_play.total_added, **summary, **extra})
        self.logger.info(
            f"step {step:>9,} | {sps:6.0f} sps | stage {cur.stage} | "
            f"return {summary.get('ep_return', float('nan')):+.3f} | win {summary.get('win_rate', float('nan')):.2f} | "
            f"dmg {summary.get('damage_dealt', float('nan')):5.1f}/{summary.get('damage_taken', float('nan')):5.1f} | "
            f"{tail}")

    def on_stage_up(self, step: int) -> None:
        cur = self.curriculum
        why = (f"after {cur.max_lesson[cur.stage - 1]} episodes, below the threshold" if cur.forced
               else "threshold reached")
        hard = not self.args.no_hard_stage and cur.stage == STAGE_HARD
        self.logger.info(f"curriculum: stage {cur.stage - 1} -> {cur.stage} at step {step:,}, {why} "
                         f"(round length {cur.round_seconds[min(cur.stage, len(cur.round_seconds) - 1)]:.0f} s)"
                         + (" - hard CPUs" if hard else "")
                         + (" - self-play starts" if cur.stage == self.self_play.start_stage else ""))
        self.writer.add_text("curriculum/events", f"stage {cur.stage} at step {step} ({why})", step)

    def on_snapshot(self, pool: SelfPlayPool, step: int) -> None:
        self.writer.add_scalar("self_play/pool_size", len(pool.snapshots), step)
        self.writer.add_scalar("self_play/snapshots_added", pool.total_added, step)
        self.logger.info(f"self-play: snapshot {pool.total_added} at step {step:,} "
                         f"(pool {len(pool.snapshots)}: steps {[s.step for s in pool.snapshots]})")

    def _eval_kwargs(self) -> Dict[str, Any]:
        keep = ("decision_period", "move_set", "observe_profile", "reset_profile_each_round", "agent_side",
                "timeout_draw_reward", "double_ko_reward", "unblocked_hit_penalty",
                "dummy_counter_chance", "dummy_counter_follow_up_chance")
        return {k: v for k, v in self.env_kwargs.items() if k in keep}

    def maybe_evaluate(self, agent, step: int, force: bool = False) -> None:
        if not force and (self.next_eval is None or step < self.next_eval):
            return
        if self.next_eval is not None:
            while self.next_eval <= step:
                self.next_eval += self.args.eval_interval
        t0 = time.time()
        opps = [o for o in self.args.eval_opponents.split(",") if o]
        res = evaluate_policy(agent, opps, self.args.eval_matches, seed=777, env_kwargs=self._eval_kwargs())
        log_to_tensorboard(self.writer, res, step)
        save_json(self.run_dir / "eval" / f"eval_step_{step}.json", res)
        o = res["overall"]
        per = ", ".join(f"{k} {v['match_win_rate']:.0%}" for k, v in res["opponents"].items())
        self.logger.info(f"eval @ {step:,}: score {o['score']:.3f} | match win: {per} ({time.time() - t0:.0f} s)")
        self.eval_history.append({"step": step, **o})
        self.last_eval_step = step
        self.eval_csv.write({"step": step, "score": o["score"], "mean_match_win_rate": o["mean_match_win_rate"],
                             "mean_round_win_rate": o["mean_round_win_rate"],
                             **{f"match_win_{k}": v["match_win_rate"] for k, v in res["opponents"].items()},
                             **{f"round_win_{k}": v["round_win_rate"] for k, v in res["opponents"].items()}})
        if o["score"] > self.best_score:
            self.best_score = o["score"]
            self.save(agent, step, self.run_dir / "checkpoints" / "best.pt", extra={"eval": res})
            self.logger.info(f"new best checkpoint (score {o['score']:.3f})")

    def maybe_checkpoint(self, agent, step: int) -> None:
        if step >= self.next_ckpt:
            while self.next_ckpt <= step:
                self.next_ckpt += self.args.checkpoint_interval
            self.save(agent, step, self.run_dir / "checkpoints" / f"step_{step}.pt")
            self.save(agent, step, self.run_dir / "checkpoints" / "latest.pt")

    def save(self, agent, step: int, path: Path, extra: Dict[str, Any] = None) -> None:
        state = {"algo": agent.algo, "agent": agent.state_dict(), "step": step, "env": self.env_kwargs,
                 "curriculum": self.curriculum.state_dict(), "self_play": self.self_play.state(),
                 "run": self.run_dir.name}
        if extra:
            state.update(extra)
        torch.save(state, path)


PROGRESS_COLUMNS = ("step", "minutes", "sps", "stage", "smoothed_reward", "stage_round_seconds", "snapshots",
                    "ep_return", "ep_decisions", "round_seconds", "win_rate", "loss_rate", "draw_rate",
                    "damage_dealt", "damage_taken", "attacks_per_round", "whiff_rate", "hit_share", "blocks_per_round",
                    "low_attack_share", "follow_up_after_hit", "follow_up_after_block",
                    "policy_loss", "value_loss", "entropy", "approx_kl", "explained_variance",
                    "td_loss", "q_values", "epsilon")


def main(argv=None) -> int:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg = build_config(args)
    env_kwargs = dict(opponent=args.opponent, round_seconds=args.round_seconds,
                      decision_period=args.decision_period, move_set=args.move_set,
                      observe_profile=not args.no_profile, agent_side=args.agent_side,
                      knockdown_bonus=args.knockdown_bonus, random_start=args.random_start,
                      timeout_draw_reward=args.timeout_draw_reward, double_ko_reward=args.double_ko_reward,
                      unblocked_hit_penalty=args.unblocked_hit_penalty,
                      self_play_share=args.self_play_share, self_play_latest_share=args.self_play_latest_share,
                      dummy_counter_chance=args.dummy_counter_chance,
                      dummy_counter_follow_up_chance=args.dummy_counter_follow_up_chance,
                      hard_stage=not args.no_hard_stage)
    run = TrainingRun(args, cfg, env_kwargs)
    run.write_config()
    log = run.logger
    log.info(f"run {run.run_dir.name}: CleanRL {args.algo.upper()} for {cfg.total_timesteps:,} steps on {run.device}, "
             f"{cfg.num_envs} envs, opponent {args.opponent}")
    log.info(f"{args.algo} config: {dataclasses.asdict(cfg)}")
    sp = run.self_play
    log.info(f"curriculum: {'with' if not args.no_hard_stage else 'without'} the hard stage; self-play "
             f"{'off' if args.no_self_play else f'from stage {sp.start_stage}, snapshot every {args.snapshot_interval:,} steps'}"
             "; evaluation vs scripted opponents only")
    if args.stop_at_step > 0:
        log.info(f"stopping at step {args.stop_at_step:,} (the first part of the {cfg.total_timesteps:,}-step run: "
                 "hyperparameter-search trial)")

    t0 = time.time()
    agent = TRAINERS[args.algo](cfg, env_kwargs, run, seed=args.seed)
    train_minutes = (time.time() - t0) / 60.0
    final_step = run.final_step or cfg.total_timesteps
    if args.eval_interval > 0 and run.last_eval_step != final_step:
        run.maybe_evaluate(agent, final_step, force=True)   # the end of the run can also become best.pt
    run.save(agent, final_step, run.run_dir / "checkpoints" / "final.pt")
    log.info(f"training done in {train_minutes:.1f} min")

    # ---------------- final evaluation: the trained agent (final and best) and the baselines, same matches
    opps = [o for o in args.final_eval_opponents.split(",") if o]
    if args.final_eval_matches > 0 and opps:
        log.info(f"final evaluation: {args.final_eval_matches} matches x {len(opps)} opponents")
        ek = run._eval_kwargs()
        named = {f"{args.algo} (final)": evaluate_policy(agent, opps, args.final_eval_matches, seed=2024,
                                                          env_kwargs=ek)}
        best_path = run.run_dir / "checkpoints" / "best.pt"
        if best_path.exists() and not args.no_final_eval_best:
            from agents import load_agent
            best, st = load_agent(best_path, args.device)
            named[f"{args.algo} (best @ {st['step']:,})"] = evaluate_policy(best, opps, args.final_eval_matches,
                                                                            seed=2024, env_kwargs=ek)
        for bname in [b for b in args.final_eval_baselines.split(",") if b]:
            named[f"baseline: {bname}"] = evaluate_policy(BASELINES[bname](), opps, args.final_eval_matches,
                                                          seed=2024, env_kwargs=ek)
        report = write_report(named, run.run_dir / "final_eval", title=f"Final evaluation: {run.run_dir.name}")
        log_to_tensorboard(run.writer, named[f"{args.algo} (final)"], final_step, prefix="final_eval")
        run.writer.add_text("final_eval/report", report.read_text(encoding="utf-8"), final_step)
        fin_res = named[f"{args.algo} (final)"]
        fin = fin_res["overall"]
        hp = {"algo": args.algo, "steps": final_step, "opponent": args.opponent, "move_set": args.move_set,
              "profile": not args.no_profile, "seed": args.seed}
        hp.update({k: (v if isinstance(v, (int, float, str, bool)) else str(v))
                   for k, v in dataclasses.asdict(cfg).items()})
        run.writer.add_hparams(
            hp,
            {"hparam/final_score": fin["score"], "hparam/final_mean_match_win": fin["mean_match_win_rate"],
             "hparam/final_mean_return": float(np.mean([o["mean_return"] for o in fin_res["opponents"].values()])),
             "hparam/best_eval_score": max(run.best_score, 0.0)},
            run_name="hparams")
        log.info(f"report: {report}")
        log.info("\n" + report.read_text(encoding="utf-8"))
    save_json(run.run_dir / "summary.json", {"train_minutes": train_minutes, "steps": final_step,
                                             "curriculum_stage": run.curriculum.stage,
                                             "best_eval_score": run.best_score, "eval_history": run.eval_history,
                                             "self_play": run.self_play.state()})
    run.progress_csv.close()
    run.eval_csv.close()
    run.writer.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
