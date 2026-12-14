"""Hyperparameter search for PPO or DQN: random search over the algorithm settings, the training procedure unchanged.

    python rl/hpsearch.py --algo ppo --trials 12 --parallel 1
    python rl/hpsearch.py --algo dqn --trials 16 --parallel 3

Each trial is the first --trial-steps steps (default 750k) of a full --total-steps run (default 2M) with one sampled
setting: train.py with --stop-at-step, so the learning-rate annealing and the epsilon schedule are exactly those of
the full run, and the curriculum, hard stage, self-play and evaluation are the usual ones. Trial 0 is the current
defaults. All trials use the same seed, so they differ only in their settings.

Objective: the trained agent's mean return per match against all 8 scripted opponents (train.py's final evaluation,
--eval-matches matches each, the same seeded matches for every trial). Unlike the score (match win rate), it doesn't
saturate once an agent wins everything: it also counts damage dealt and taken, so K.O.s beat wins on time.

Everything goes to rl/runs/hpsearch_<algo>/ (--name to change it):
    trial_<nn>/        each trial's full train.py run (train.log, progress.csv, tb/, eval/, final_eval/, checkpoints/)
    plan.json          the sampled settings of every trial (from --seed: the same plan every time)
    trials.csv         one row per finished trial: settings, objective, score, win rates, return per opponent
    report.md          trials ranked by objective, the best settings and the command for the full run
    tb/                TensorBoard: HParams tab (settings vs results of every trial), search/objective
    search.log         what was started and finished

A trial that fails is run again once at the end of the queue (--retries); its output is kept as trial_<nn>.failed<k>.
Restarting the same command continues the search: finished trials are kept, unfinished ones are renamed
trial_<nn>.incomplete<k> and run again. The full run of the best settings is a normal train.py run (see report.md).
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

RL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RL_DIR))

import numpy as np  # noqa: E402

# ---------------------------------------------------------------- search spaces
# ("choice", [values]) / ("loguniform", low, high) / ("uniform", low, high); keys are Args fields (CleanRL names).
# PPO's minibatch count is derived from the sampled minibatch size so that it divides the batch (8 envs x num_steps).
SPACES: Dict[str, Dict[str, tuple]] = {
    "ppo": {
        "learning_rate": ("loguniform", 1e-4, 1e-3),
        "num_steps": ("choice", [256, 640, 1280]),
        "minibatch_size": ("choice", [256, 512, 1024]),
        "update_epochs": ("choice", [3, 4, 6, 10]),
        "ent_coef": ("loguniform", 1e-3, 3e-2),
        "gamma": ("choice", [0.98, 0.99, 0.995]),
        "gae_lambda": ("choice", [0.9, 0.95, 0.98]),
        "clip_coef": ("choice", [0.1, 0.2, 0.3]),
        "hidden_size": ("choice", [128, 256, 512]),
    },
    "dqn": {
        "learning_rate": ("loguniform", 5e-5, 1e-3),
        "buffer_size": ("choice", [50_000, 100_000, 200_000, 500_000]),
        "batch_size": ("choice", [64, 128, 256]),
        "gamma": ("choice", [0.98, 0.99, 0.995]),
        "target_network_frequency": ("choice", [250, 500, 1000, 2000]),
        "train_frequency": ("choice", [2, 4, 8]),
        "exploration_fraction": ("uniform", 0.1, 0.5),
        "end_e": ("choice", [0.01, 0.05, 0.1]),
        "hidden_sizes": ("choice", ["120,84", "256,256", "512,256"]),
    },
}
EVAL_OPPS = "dummy_idle,dummy_block,dummy_attack,cpu,cpu_random,cpu_random_fast,cpu_punisher,random"


def defaults(algo: str) -> Dict[str, Any]:
    from agents import CONFIGS
    cfg = CONFIGS[algo]()
    out = {k: getattr(cfg, k) for k in SPACES[algo] if hasattr(cfg, k)}
    if algo == "ppo":
        out["minibatch_size"] = cfg.num_envs * cfg.num_steps // cfg.num_minibatches
    return out


def sample(algo: str, rng: np.random.Generator) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, spec in SPACES[algo].items():
        if spec[0] == "choice":
            v = spec[1][int(rng.integers(len(spec[1])))]
        elif spec[0] == "loguniform":
            v = float(math.exp(rng.uniform(math.log(spec[1]), math.log(spec[2]))))
            v = float(f"{v:.3g}")
        else:
            v = float(f"{rng.uniform(spec[1], spec[2]):.3g}")
        out[k] = v.item() if hasattr(v, "item") else v
    return out


def to_settings(algo: str, params: Dict[str, Any], num_envs: int = 8) -> Dict[str, Any]:
    """Search parameters -> Args fields (PPO: minibatch size -> num_minibatches)."""
    s = dict(params)
    if algo == "ppo":
        batch = num_envs * int(s["num_steps"])
        s["num_minibatches"] = max(1, batch // int(s.pop("minibatch_size")))
    return s


def make_plan(algo: str, trials: int, seed: int) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    plan = [defaults(algo)]
    while len(plan) < trials:
        p = sample(algo, rng)
        if p not in plan:
            plan.append(p)
    return plan[:trials]


# ---------------------------------------------------------------- results
def read_result(trial_dir: Path) -> Dict[str, Any] | None:
    path = trial_dir / "final_eval" / "eval_results.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    key = next(k for k in data if k.endswith("(final)"))
    res = data[key]
    returns = {o: v["mean_return"] for o, v in res["opponents"].items()}
    summary = json.loads((trial_dir / "summary.json").read_text(encoding="utf-8"))
    return {"objective": float(np.mean(list(returns.values()))), "score": res["overall"]["score"],
            "mean_match_win_rate": res["overall"]["mean_match_win_rate"],
            "mean_round_win_rate": res["overall"]["mean_round_win_rate"],
            "ko_win_share": float(np.mean([v["ko_win_share"] for v in res["opponents"].values()])),
            "train_minutes": summary["train_minutes"], "steps": summary["steps"],
            "final_stage": summary["curriculum_stage"], **{f"return_{o}": r for o, r in returns.items()}}


class Search:
    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.dir = Path(a.runs_dir) / (a.name or f"hpsearch_{a.algo}")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log = logging.getLogger(f"hpsearch_{a.algo}")
        self.log.setLevel(logging.INFO)
        if not self.log.handlers:
            fmt = logging.Formatter("%(asctime)s | %(message)s", "%Y-%m-%d %H:%M:%S")
            for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(self.dir / "search.log", encoding="utf-8")):
                h.setFormatter(fmt)
                self.log.addHandler(h)
        self.plan = make_plan(a.algo, a.trials, a.seed)
        plan_path = self.dir / "plan.json"
        if plan_path.exists():
            old = json.loads(plan_path.read_text(encoding="utf-8"))["trials"]
            if old[:len(self.plan)] != self.plan[:len(old)]:
                raise SystemExit(f"{plan_path} holds a different plan (other --seed?); use another --name")
        (self.dir / "plan.json").write_text(json.dumps({
            "algo": a.algo, "seed": a.seed, "trial_steps": a.trial_steps, "total_steps": a.total_steps,
            "eval_matches": a.eval_matches, "objective": "mean return per match vs " + EVAL_OPPS,
            "space": {k: list(v) for k, v in SPACES[a.algo].items()}, "trials": self.plan}, indent=2), encoding="utf-8")
        self.results: Dict[int, Dict[str, Any]] = {}

    def trial_dir(self, i: int) -> Path:
        return self.dir / f"trial_{i:02d}"

    def command(self, i: int) -> List[str]:
        a = self.a
        settings = to_settings(a.algo, self.plan[i])
        cmd = [sys.executable, str(RL_DIR / "train.py"), "--algo", a.algo, "--total-steps", str(a.total_steps),
               "--stop-at-step", str(a.trial_steps), "--runs-dir", str(self.dir), "--run-name", self.trial_dir(i).name,
               "--seed", str(a.seed), "--eval-interval", str(a.eval_interval), "--eval-matches", "10",
               "--final-eval-matches", str(a.eval_matches), "--final-eval-opponents", EVAL_OPPS,
               "--final-eval-baselines", "", "--no-final-eval-best", "--checkpoint-interval", str(a.total_steps)]
        cmd += ["--async-envs"] if a.algo == "ppo" else ["--device", "cpu", "--log-interval", "25000"]
        for k, v in settings.items():
            cmd += ["--set", f"{k}={v}"]
        return cmd

    def run(self) -> None:
        a = self.a
        todo = []
        for i in range(len(self.plan)):
            res = read_result(self.trial_dir(i))
            if res is not None:
                self.results[i] = res
                continue
            if self.trial_dir(i).exists():   # started but not finished: keep it aside, run it again
                self._set_aside(i, "incomplete")
            todo.append(i)
        self.log.info(f"search {self.dir.name}: {len(self.plan)} trials ({len(self.results)} done, {len(todo)} to run),"
                      f" {a.parallel} at a time, {a.trial_steps:,} of {a.total_steps:,} steps each")
        self.write_outputs()
        env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads))
        running: Dict[int, tuple] = {}
        attempts: Dict[int, int] = {}
        while todo or running:
            while todo and len(running) < a.parallel:
                i = todo.pop(0)
                self.trial_dir(i).mkdir(parents=True, exist_ok=True)
                out = open(self.trial_dir(i) / "console.log", "w", encoding="utf-8")
                proc = subprocess.Popen(self.command(i), stdout=out, stderr=subprocess.STDOUT, env=env, cwd=RL_DIR.parent)
                running[i] = (proc, out, time.time())
                attempts[i] = attempts.get(i, 0) + 1
                self.log.info(f"trial {i:02d} started (pid {proc.pid}): {to_settings(a.algo, self.plan[i])}")
            time.sleep(5)
            for i, (proc, out, t0) in list(running.items()):
                if proc.poll() is None:
                    continue
                out.close()
                del running[i]
                res = read_result(self.trial_dir(i))
                if proc.returncode != 0 or res is None:
                    self.log.info(f"trial {i:02d} FAILED (exit {proc.returncode}), see {self.trial_dir(i) / 'console.log'}")
                    if attempts[i] <= a.retries:   # e.g. a crash while starting: try again at the end of the queue
                        kept = self._set_aside(i, "failed")
                        self.log.info(f"trial {i:02d} queued again (attempt {attempts[i] + 1}); its output: {kept.name}")
                        todo.append(i)
                    continue
                self.results[i] = res
                best = max(self.results, key=lambda j: self.results[j]["objective"])
                self.log.info(f"trial {i:02d} done in {(time.time() - t0) / 60:.0f} min: objective {res['objective']:+.3f}"
                              f" (score {res['score']:.3f}, round win {res['mean_round_win_rate']:.0%}) | best so far:"
                              f" trial {best:02d} {self.results[best]['objective']:+.3f}")
                self.write_outputs()
        self.write_outputs(final=True)

    def _set_aside(self, i: int, why: str) -> Path:
        """Rename an unfinished trial folder to trial_<nn>.<why><k> so the trial can run again."""
        k = 1
        while self.trial_dir(i).with_name(f"{self.trial_dir(i).name}.{why}{k}").exists():
            k += 1
        target = self.trial_dir(i).with_name(f"{self.trial_dir(i).name}.{why}{k}")
        self.trial_dir(i).rename(target)
        return target

    # ---------------------------------------------------------------- outputs
    def write_outputs(self, final: bool = False) -> None:
        a = self.a
        done = sorted(self.results, key=lambda j: -self.results[j]["objective"])
        keys = list(SPACES[a.algo])
        rows = [{"trial": i, **self.plan[i], **self.results[i]} for i in sorted(self.results)]
        if rows:
            cols = list(rows[0].keys())
            with open(self.dir / "trials.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerows(rows)
        (self.dir / "results.json").write_text(json.dumps(
            {"ranking": [{"trial": i, "settings": to_settings(a.algo, self.plan[i]), **self.results[i]} for i in done]},
            indent=2), encoding="utf-8")
        self._tensorboard()
        lines = [f"# Hyperparameter search: {a.algo.upper()} ({self.dir.name})", "",
                 f"Random search, {len(self.plan)} trials (trial 0 = the current defaults), {len(self.results)} finished. "
                 f"Each trial is the first {a.trial_steps:,} steps of a {a.total_steps:,}-step run (same curriculum, "
                 f"self-play and schedules), seed {a.seed}.", "",
                 f"**Objective:** mean return per match against the 8 scripted opponents ({EVAL_OPPS.replace(',', ', ')}),"
                 f" {a.eval_matches} seeded matches each. Score = mean match win rate against dummy_block, cpu, "
                 "cpu_random, cpu_punisher.", "", "## Trials, best first", "",
                 "| trial | objective | score | match win | round win | K.O. share | stage | min | "
                 + " | ".join(keys) + " |", "|" + "---|" * (8 + len(keys))]
        for i in done:
            r = self.results[i]
            lines.append(f"| {i:02d}{' (defaults)' if i == 0 else ''} | {r['objective']:+.3f} | {r['score']:.3f} | "
                         f"{r['mean_match_win_rate']:.0%} | {r['mean_round_win_rate']:.0%} | {r['ko_win_share']:.0%} | "
                         f"{r['final_stage']} | {r['train_minutes']:.0f} | "
                         + " | ".join(_fmt(self.plan[i][k]) for k in keys) + " |")
        if done:
            best = done[0]
            sets = " ".join(f"--set {k}={v}" for k, v in to_settings(a.algo, self.plan[best]).items())
            extra = "--async-envs" if a.algo == "ppo" else "--device cpu --log-interval 25000"
            lines += ["", f"## Best: trial {best:02d}", "", "```json",
                      json.dumps(to_settings(a.algo, self.plan[best]), indent=2), "```", "",
                      "Return per opponent of the best trial and of the defaults:", "",
                      "| opponent | best | defaults |", "|---|---|---|"]
            for o in EVAL_OPPS.split(","):
                d = self.results.get(0, {}).get(f"return_{o}")
                lines.append(f"| {o} | {self.results[best][f'return_{o}']:+.2f} | "
                             f"{'' if d is None else f'{d:+.2f}'} |")
            lines += ["", "Full run with these settings:", "", "```powershell",
                      f"python rl/train.py --algo {a.algo} --total-steps {a.total_steps} --run-name {a.algo}_v2_tuned {extra} "
                      f"--eval-interval 250000 --eval-matches 10 --final-eval-matches 20 {sets}", "```"]
        failed = [i for i in range(len(self.plan)) if i not in self.results and self.trial_dir(i).exists()]
        if final and failed:
            lines += ["", f"Failed trials: {', '.join(f'{i:02d}' for i in failed)} (see their console.log)."]
        (self.dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _tensorboard(self) -> None:
        from torch.utils.tensorboard import SummaryWriter
        tb = self.dir / "tb"
        written = set()
        marker = tb / "written.json"
        if marker.exists():
            written = set(json.loads(marker.read_text(encoding="utf-8")))
        new = [i for i in sorted(self.results) if i not in written]
        if not new:
            return
        w = SummaryWriter(str(tb))
        for i in new:
            r = self.results[i]
            hp = {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in self.plan[i].items()}
            hp["trial"] = i
            metrics = {f"hparam/{k}": float(r[k]) for k in ("objective", "score", "mean_match_win_rate",
                                                            "mean_round_win_rate", "ko_win_share")}
            w.add_hparams(hp, metrics, run_name=f"trial_{i:02d}")
            n = len(written) + 1
            w.add_scalar("search/objective", r["objective"], n)
            w.add_scalar("search/best_objective", max(self.results[j]["objective"] for j in list(written) + [i]), n)
            written.add(i)
        w.close()
        marker.write_text(json.dumps(sorted(written)), encoding="utf-8")


def _fmt(v: Any) -> str:
    return f"{v:.3g}" if isinstance(v, float) else str(v)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", choices=sorted(SPACES), required=True)
    p.add_argument("--trials", type=int, default=12, help="number of settings tried, trial 0 = the defaults")
    p.add_argument("--parallel", type=int, default=1, help="trials run at the same time")
    p.add_argument("--trial-steps", type=int, default=750_000, help="steps each trial trains (--stop-at-step)")
    p.add_argument("--total-steps", type=int, default=2_000_000, help="the full run the schedules are set for")
    p.add_argument("--eval-matches", type=int, default=10, help="matches per opponent for the objective")
    p.add_argument("--eval-interval", type=int, default=250_000, help="periodic evaluations inside a trial")
    p.add_argument("--seed", type=int, default=1, help="training seed of every trial, and the sampling seed")
    p.add_argument("--retries", type=int, default=1, help="times a failed trial is run again")
    p.add_argument("--threads", type=int, default=2, help="torch CPU threads per trial (OMP_NUM_THREADS)")
    p.add_argument("--name", default=None, help="folder in --runs-dir (default hpsearch_<algo>)")
    p.add_argument("--runs-dir", default=str(RL_DIR / "runs"))
    a = p.parse_args(argv)
    Search(a).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
