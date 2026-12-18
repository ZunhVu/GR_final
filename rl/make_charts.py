"""Thesis charts from the runs that already exist (it only reads them, nothing is trained or evaluated).

    python rl/make_charts.py                  # the agents in the game (v3 3M): writes rl/charts/*.png
    python rl/make_charts.py --ppo-run ppo_v2_tuned --dqn-run dqn_v2_tuned \
        --head-to-head rl/eval_reports/head_to_head --out rl/charts/v2      # the earlier tuned agents

Reads:
    rl/runs/<ppo run>/, rl/runs/<dqn run>/    progress.csv, eval/eval_history.csv, final_eval/eval_results.json
    rl/runs/hpsearch_ppo/, hpsearch_dqn/      results.json
Charts:
    1_eval_win_rate.png        mean match win rate against the scripted opponents during training
    2_training_return.png      training return per episode, with the curriculum stages
    3_final_eval_style.png     final agents per opponent: damage taken, blocks, round length
    4_hpsearch.png             every hyperparameter-search trial's objective, the chosen one marked
    5_head_to_head.png         PPO vs DQN (from a rl/head_to_head.py report, --head-to-head): result and play style
Needs matplotlib (only the standard library otherwise).
"""
from __future__ import annotations

import argparse
import csv
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RL_DIR = Path(__file__).resolve().parent

# colours: one per agent, the same in every chart
PPO_COLOR = "#257de0"
DQN_COLOR = "#f47230"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
MUTED = "#c8c8c8"

# curriculum stages before the hard stage; runs from 18 Dec 2026 on have the attack and block dummies as two stages
STAGES_BEFORE_HARD = ["idle dummy", "attack dummy", "block dummy", "random CPU"]
STAGES_BEFORE_HARD_OLD = ["idle dummy", "block / attack dummy", "random CPU"]
OPPONENTS = ["dummy_idle", "dummy_block", "dummy_attack", "cpu", "cpu_random", "cpu_random_fast", "cpu_punisher", "random"]


def style():
    plt.rcParams.update({
        "font.size": 10, "font.family": "DejaVu Sans",
        "text.color": TEXT, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "axes.edgecolor": MUTED, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
    })


def read_csv(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def steps_axis(ax):
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e6:g}M" if v else "0"))
    ax.set_xlabel("training steps")


# ---------------------------------------------------------------- 1: evaluation win rate during training

def chart_eval_win_rate(runs, out: Path):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for name, run, color in runs:
        rows = read_csv(run / "eval" / "eval_history.csv")
        x = [num(r["step"]) for r in rows]
        y = [num(r["mean_match_win_rate"]) * 100 for r in rows]
        ax.plot(x, y, color=color, lw=2, marker="o", ms=6, mec="white", mew=1.5, label=name)
        ax.annotate(f"{name} {y[-1]:.0f}%", (x[-1], y[-1]), xytext=(8, -12 if name == "DQN" else 6),
                    textcoords="offset points", color=TEXT, fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_ylabel("match win rate (%)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
    steps_axis(ax)
    ax.set_title("Win rate against the scripted opponents during training")
    ax.text(0, -0.28, "Mean over the 6 evaluation opponents (dummy_block, dummy_attack, cpu, cpu_random, cpu_random_fast, "
                      "cpu_punisher), 10 matches each, every 250k steps. One training run (seed 1) per algorithm.",
            transform=ax.transAxes, fontsize=8, color=TEXT_2, wrap=True)
    ax.legend(loc="lower right")
    fig.savefig(out / "1_eval_win_rate.png")
    plt.close(fig)


# ---------------------------------------------------------------- 2: training return with curriculum stages

def rolling(values, window):
    out = []
    for i in range(len(values)):
        part = [v for v in values[max(0, i - window + 1): i + 1] if v is not None]
        out.append(sum(part) / len(part) if part else None)
    return out


def stage_names(run: Path):
    """The run's curriculum stages by number, from its config.json (old runs: one dummy stage, new: two)."""
    path = run / "config.json"
    cfg = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    cur = cfg.get("curriculum", {})
    hard = bool(cur.get("hard_stage"))
    self_play = cfg.get("self_play", {}).get("start_stage") or len(cur.get("thresholds", [])) or 4
    before = STAGES_BEFORE_HARD if self_play - hard == len(STAGES_BEFORE_HARD) else STAGES_BEFORE_HARD_OLD
    return before + (["hard CPUs"] if hard else []) + ["self-play"]


def chart_training_return(runs, out: Path):
    fig, axes = plt.subplots(len(runs), 1, figsize=(7.5, 2.5 * len(runs) + 0.9), sharex=True)
    for ax, (name, run, color) in zip(axes, runs):
        rows = read_csv(run / "progress.csv")
        x = [num(r["step"]) for r in rows]
        raw = [num(r["ep_return"]) for r in rows]
        st = [int(float(r["stage"])) for r in rows]
        # curriculum stages as alternating bands, numbered at the top
        starts = [0] + [i for i in range(1, len(st)) if st[i] != st[i - 1]]
        for k, i in enumerate(starts):
            x0 = 0 if i == 0 else x[i]
            x1 = x[starts[k + 1]] if k + 1 < len(starts) else x[-1]
            if k % 2 == 1:
                ax.axvspan(x0, x1, color="#f2f2f2", lw=0, zorder=0)
            ax.text(x0 + 8e3, 1.01, str(st[i]), transform=ax.get_xaxis_transform(), fontsize=8, color=TEXT_2,
                    va="bottom")
        ax.plot(x, raw, color=color, lw=1, alpha=0.3)
        ax.plot(x, rolling(raw, 10), color=color, lw=2, label=name)
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_ylabel("return per episode")
        ax.set_title(name, pad=14)
    steps_axis(axes[-1])
    fig.suptitle("Training return and curriculum stages", x=0.02, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    names = {name: stage_names(run) for name, run, _ in runs}
    selfplay = {name: next((num(r["step"]) for r in read_csv(run / "progress.csv")
                            if int(float(r["stage"])) == len(names[name]) - 1), None)
                for name, run, _ in runs}
    sp = ", ".join(f"{n} at {v / 1e3:.0f}k steps" for n, v in selfplay.items() if v)
    layouts = {tuple(v) for v in names.values()}
    describe = lambda st: ", ".join(f"{i} {s}" for i, s in enumerate(st))   # noqa: E731
    stages = (describe(next(iter(layouts))) if len(layouts) == 1
              else "; ".join(f"{n}: {describe(st)}" for n, st in names.items()))
    fig.text(0.02, 0.01, textwrap.fill(
        f"Stages (numbers at the top): {stages} "
        f"(self-play reached by {sp}). Faint line: mean return of the episodes in each logging window; bold: rolling mean of 10 "
        "windows. The opponents get harder at each stage, so drops at stage changes are expected; in self-play 70% "
        "of the rounds are against copies of the agent itself, which pulls the return down.", 125), fontsize=7.5, color=TEXT_2)
    fig.savefig(out / "2_training_return.png")
    plt.close(fig)


# ---------------------------------------------------------------- 3: final evaluation, play style per opponent

def final_results(run: Path, prefix: str):
    d = json.loads((run / "final_eval" / "eval_results.json").read_text(encoding="utf-8"))
    key = f"{prefix} (final)"
    return d[key]["opponents"], d[key]["overall"]


def chart_final_eval(runs, out: Path):
    data = [(name, *final_results(run, name.lower()), color) for name, run, color in runs]
    metrics = [("damage_taken_per_round", "damage taken per round", "{:.0f}"),
               ("blocks_per_round", "blocks per round", "{:.1f}"),
               ("round_seconds", "round length (s)", "{:.0f}")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(10, 4.2), sharey=True)
    n = len(data)
    h = 0.8 / n
    ys = range(len(OPPONENTS))
    for ax, (key, title, fmt) in zip(axes, metrics):
        vmax = max(ops[o][key] for _, ops, _, _ in data for o in OPPONENTS)
        for j, (name, ops, _, color) in enumerate(data):
            vals = [ops[o][key] for o in OPPONENTS]
            pos = [y - 0.4 + h * (j + 0.5) for y in ys]
            ax.barh(pos, vals, height=h - 0.04, color=color, label=name)
            for p, v in zip(pos, vals):
                ax.text(v + vmax * 0.02, p, fmt.format(v), va="center", fontsize=7.5, color=TEXT)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0, vmax * 1.18)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(list(ys))
    axes[0].set_yticklabels(OPPONENTS)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, fontsize=9)
    m = data[0][2].get("matches_per_opponent", "?")
    fig.suptitle("Final agents against each scripted opponent", x=0.01, ha="left", fontweight="bold", fontsize=12)
    # which matches the agents didn't win (read from the results, not assumed)
    lost = [f"{name} won {ops[o]['match_win_rate']:.0%} against {o}" for name, ops, _, _ in data for o in OPPONENTS
            if ops[o]["match_win_rate"] < 1.0]
    result = ("Both agents won every match against every opponent" if not lost
              else "The agents won every match except: " + ", ".join(lost))
    fig.text(0.01, -0.04, f"{m} full matches per opponent (first to 2 rounds, 100 s rounds), evaluation seed 2024. "
                          f"{result}; a 100 s round ended on time.",
             fontsize=8, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(out / "3_final_eval_style.png")
    plt.close(fig)


# ---------------------------------------------------------------- 4: hyperparameter search

def chart_hpsearch(out: Path):
    searches = [("PPO", "hpsearch_ppo", PPO_COLOR), ("DQN", "hpsearch_dqn", DQN_COLOR)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, (name, folder, color) in zip(axes, searches):
        rank = json.loads((RL_DIR / "runs" / folder / "results.json").read_text(encoding="utf-8"))["ranking"]
        rank = sorted(rank, key=lambda t: -t["objective"])
        vals = [t["objective"] for t in rank]
        colors = [color if i == 0 else MUTED for i in range(len(rank))]
        x = range(len(rank))
        ax.bar(x, vals, color=colors, width=0.7)
        ax.set_xticks(list(x))
        ax.set_xticklabels([str(t["trial"]) for t in rank], fontsize=8)
        ax.set_xlabel("trial (sorted by objective)")
        ax.axhline(0, color=MUTED, lw=1)
        ax.annotate(f"chosen: {vals[0]:.2f}", (0, vals[0]), xytext=(0, 4), textcoords="offset points",
                    ha="left", fontsize=8, color=TEXT)
        ax.set_title(f"{name}: {len(rank)} trials", fontsize=10)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("objective (mean return)")
    fig.suptitle("Hyperparameter search", x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.text(0.01, -0.05, "Random search, seed 1. Each trial trains for the first 750k steps of a full run; objective = mean "
                          "return per match against the 8 scripted opponents. The trial counts differ (10 vs 14).",
             fontsize=8, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(out / "4_hpsearch.png")
    plt.close(fig)


# ---------------------------------------------------------------- 5: head-to-head (if head_to_head.py has run)

def chart_head_to_head(path: Path, out: Path) -> bool:
    if not path.exists():
        return False
    res = json.loads(path.read_text(encoding="utf-8"))
    o, st = res["overall"], res["style"]
    metrics = [("damage_dealt_per_round", "damage dealt per round", "{:.0f}"),
               ("blocks_per_round", "blocks per round", "{:.1f}"),
               ("counter_hits_per_round", "counter hits per round", "{:.1f}"),
               ("knockdowns_per_round", "knockdowns per round", "{:.1f}"),
               ("whiff_rate", "whiff rate", "{:.0%}")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(11, 2.6))
    names = [("PPO", PPO_COLOR), ("DQN", DQN_COLOR)]
    for ax, (key, title, fmt) in zip(axes, metrics):
        vals = [st[n][key] for n, _ in names]
        vmax = max(vals) or 1
        ax.barh([0, 1], vals, height=0.6, color=[c for _, c in names])
        for y, v in zip([0, 1], vals):
            ax.text(v + vmax * 0.03, y, fmt.format(v), va="center", fontsize=8.5, color=TEXT)
        ax.set_yticks([0, 1])
        ax.set_yticklabels([n for n, _ in names] if ax is axes[0] else ["", ""])
        ax.invert_yaxis()
        ax.set_xlim(0, vmax * 1.35)
        ax.set_title(title, fontsize=9.5)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="x", labelsize=8)
        if key == "whiff_rate":
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    s = res["settings"]
    fig.suptitle(f"PPO vs DQN head-to-head: DQN won {o['dqn']} of {o['matches']} matches, PPO {o['ppo']}, "
                 f"draws {o['draw']}", x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    ci = o["dqn_win_rate_ci95"]
    fig.text(0.01, 0.01, textwrap.fill(
        f"Full matches (first to 2 rounds, 100 s rounds), each network half the matches on each side, seed {s['seed']}. "
        f"PPO samples its policy and DQN takes its best action, as in the game; {res['distinct_matches']} of "
        f"{o['matches']} matches differ. DQN match win rate 95% CI {ci[0]:.0%}–{ci[1]:.0%}. Play style from each "
        "network's own side in these matches. One training run (seed 1) per algorithm.", 150),
        fontsize=7.5, color=TEXT_2)
    fig.savefig(out / "5_head_to_head.png")
    plt.close(fig)
    return True


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ppo-run", default="ppo_v3_3m", help="PPO run in rl/runs (default: the PPO agent in the game)")
    p.add_argument("--dqn-run", default="dqn_v3_3m", help="DQN run in rl/runs (default: the DQN agent in the game)")
    p.add_argument("--head-to-head", default=str(RL_DIR / "eval_reports" / "head_to_head_3m"),
                   help="folder of the head_to_head.py report for these two runs (its --out)")
    p.add_argument("--out", default=str(RL_DIR / "charts"))
    args = p.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = [("PPO", RL_DIR / "runs" / args.ppo_run, PPO_COLOR), ("DQN", RL_DIR / "runs" / args.dqn_run, DQN_COLOR)]
    style()
    chart_eval_win_rate(runs, out)
    chart_training_return(runs, out)
    chart_final_eval(runs, out)
    chart_hpsearch(out)
    if not chart_head_to_head(Path(args.head_to_head) / "head_to_head.json", out):
        print(f"no head-to-head report in {args.head_to_head} (run rl/head_to_head.py --out ...): chart 5 skipped")
    print(f"charts written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
