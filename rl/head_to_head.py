"""Head-to-head: the trained PPO agent against the trained DQN agent, in full matches (evaluation only).

    python rl/head_to_head.py                                  # the agents in the game (both tuned runs' final.pt)
    python rl/head_to_head.py --matches 400 --out rl/eval_reports/h2h_400
    python rl/head_to_head.py --ppo A.pt --dqn B.pt --dqn-epsilon 0.05

Training never lets two agents play each other (see train.py / agents/selfplay.py); this script only measures them
against each other afterwards. It uses the env's "policy" opponent, the same one self-play uses: the opponent network
sees the game from its own side (its own 47 observations and opponent profile) and decides on the same tick.

Fairness:
  - The matches are split into 4 equal blocks: PPO as the env's agent on P1 / P2, then DQN as the env's agent on
    P1 / P2. So each network plays half its matches on each side, and which one is "the agent" doesn't matter.
  - Both act as they do in the game (NeuralOpponent): PPO samples its policy, DQN takes its best action
    (--dqn-epsilon 0 by default). PPO's sampling is what makes matches differ; the report counts the distinct
    matches so you can check they aren't one match repeated (with --ppo-greedy and epsilon 0 they would be).
  - Full matches like the game: first to 2 rounds, 100 s rounds, spawn positions.

Output (in --out, default rl/eval_reports/head_to_head/):
    head_to_head.json   everything: settings, outcome per block and overall, each agent's play style
    head_to_head.md     the same as tables
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

RL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RL_DIR))

from agents import load_agent  # noqa: E402
from agents.evaluation import summarize_matches, wilson  # noqa: E402
from agents.selfplay import freeze  # noqa: E402
from fightenv import finished_episodes, make_vec_env  # noqa: E402

DEFAULT_PPO = RL_DIR / "runs" / "ppo_v2_tuned" / "checkpoints" / "final.pt"
DEFAULT_DQN = RL_DIR / "runs" / "dqn_v2_tuned" / "checkpoints" / "final.pt"

STYLE_KEYS = ["round_win_rate", "damage_dealt_per_round", "damage_taken_per_round", "ko_win_share", "round_seconds",
              "attacks_per_round", "whiff_rate", "blocks_per_round", "counter_hits_per_round", "knockdowns_per_round",
              "low_attack_share", "follow_up_after_hit", "follow_up_after_block"]


def play_block(agent, opponent, side: str, n_matches: int, seed: int, n_parallel: int) -> List[Dict[str, Any]]:
    """n_matches full matches: `agent` plays the env's agent side (`side`), `opponent` the policy opponent."""
    kw = dict(opponent="policy", opponent_policy=opponent, agent_side=side, episode="match", round_seconds=100.0)
    n_envs = max(1, min(n_parallel, n_matches))
    quota = np.array([n_matches // n_envs + (i < n_matches % n_envs) for i in range(n_envs)])
    envs = make_vec_env(n_envs, kw, seed=seed)
    agent._rng = np.random.default_rng(seed)        # the agent side's own sampling, seeded
    obs, info = envs.reset(seed=seed)
    done = np.zeros(n_envs, dtype=int)
    out: List[Dict[str, Any]] = []
    while np.any(done < quota):
        acts = agent.act(obs, info["action_mask"])
        obs, _, term, trunc, info = envs.step(acts)
        for ep in finished_episodes(info, np.logical_or(term, trunc)):
            i = ep["env"]
            if done[i] < quota[i]:
                done[i] += 1
                out.append(ep)
    envs.close()
    return out


def match_key(m: Dict[str, Any]):
    """What tells two matches apart (to check they aren't one match repeated)."""
    return (m.get("match_winner"), m.get("wins"), m.get("losses"), m.get("ticks"), m.get("damage_dealt"),
            m.get("damage_taken"), m.get("attacks_started"), m.get("blocks"))


def outcome(ms: List[Dict[str, Any]], ppo_is_agent: bool) -> Dict[str, int]:
    """PPO wins / DQN wins / draws / unfinished, from match_winner (1 = the env's agent won)."""
    ppo_win = 1 if ppo_is_agent else 0
    c = {"ppo": 0, "dqn": 0, "draw": 0, "unfinished": 0}
    for m in ms:
        w = m["match_winner"]
        if w == -1:
            c["draw"] += 1
        elif w == -2:
            c["unfinished"] += 1
        elif w == ppo_win:
            c["ppo"] += 1
        else:
            c["dqn"] += 1
    return c


def rates(c: Dict[str, int]) -> Dict[str, Any]:
    n = sum(c.values())
    return {"matches": n, **c,
            "ppo_win_rate": c["ppo"] / n if n else 0.0, "ppo_win_rate_ci95": list(wilson(c["ppo"], n)),
            "dqn_win_rate": c["dqn"] / n if n else 0.0, "dqn_win_rate_ci95": list(wilson(c["dqn"], n)),
            "draw_rate": c["draw"] / n if n else 0.0}


def add(a: Dict[str, int], b: Dict[str, int]) -> Dict[str, int]:
    return {k: a.get(k, 0) + b.get(k, 0) for k in set(a) | set(b)}


def pct(x: float) -> str:
    return f"{x:.0%}"


def write_markdown(res: Dict[str, Any], path: Path) -> None:
    s = res["settings"]
    lines = ["# Head-to-head: PPO vs DQN", "",
             f"{res['overall']['matches']} full matches (first to 2 rounds, 100 s rounds), seed {s['seed']}. "
             f"PPO: `{s['ppo_checkpoint']}` ({'samples its policy' if s['ppo_sample'] else 'greedy'}); "
             f"DQN: `{s['dqn_checkpoint']}` (random action chance {s['dqn_epsilon']:.0%}). "
             f"Each network played half its matches on each side. "
             f"{res['distinct_matches']} of {res['overall']['matches']} matches are different.", "",
             "## Outcome", "",
             "| | matches | PPO wins | 95% CI | DQN wins | 95% CI | draws | unfinished |",
             "|---|---|---|---|---|---|---|---|"]

    def row(label, r):
        ci = lambda k: f"{r[k][0]:.0%}–{r[k][1]:.0%}"   # noqa: E731
        return (f"| {label} | {r['matches']} | {pct(r['ppo_win_rate'])} | {ci('ppo_win_rate_ci95')} | "
                f"{pct(r['dqn_win_rate'])} | {ci('dqn_win_rate_ci95')} | {pct(r['draw_rate'])} | {r['unfinished']} |")

    lines.append(row("**all**", res["overall"]))
    lines.append(row("PPO on P1 (DQN on P2)", res["by_side"]["ppo_p1"]))
    lines.append(row("PPO on P2 (DQN on P1)", res["by_side"]["ppo_p2"]))
    lines += ["", "## Play style in these matches", "",
              "From each network's own side, over the matches where it was the env's agent (both sides).", "",
              "| | " + " | ".join(STYLE_KEYS) + " |", "|---|" + "---|" * len(STYLE_KEYS)]
    for name in ("PPO", "DQN"):
        st = res["style"][name]
        lines.append(f"| {name} | " + " | ".join(f"{st[k]:.2f}" for k in STYLE_KEYS) + " |")
    lines += ["", "## Blocks (raw counts)", "", "| block | env agent | side | matches | PPO | DQN | draws |",
              "|---|---|---|---|---|---|---|"]
    for b in res["blocks"]:
        c = b["outcome"]
        lines.append(f"| {b['name']} | {b['agent']} | {b['side']} | {b['matches']} | {c['ppo']} | {c['dqn']} | {c['draw']} |")
    lines += ["", "One training run (seed 1) per algorithm: this compares these two agents, not PPO and DQN in general.",
              "The 95% CI (Wilson) covers the randomness of the matches, not of training."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ppo", default=str(DEFAULT_PPO), help="PPO checkpoint (.pt from train.py)")
    p.add_argument("--dqn", default=str(DEFAULT_DQN), help="DQN checkpoint (.pt from train.py)")
    p.add_argument("--matches", type=int, default=200, help="total matches, split into 4 equal blocks")
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--parallel", type=int, default=8, help="matches played side by side")
    p.add_argument("--dqn-epsilon", type=float, default=0.0, help="DQN's random action chance (the game uses 0)")
    p.add_argument("--ppo-greedy", action="store_true", help="PPO takes its most likely action (the game samples)")
    p.add_argument("--out", default=str(RL_DIR / "eval_reports" / "head_to_head"))
    args = p.parse_args(argv)

    t0 = time.time()
    rel = lambda x: Path(x).resolve().relative_to(RL_DIR.parent).as_posix() \
        if Path(x).resolve().is_relative_to(RL_DIR.parent) else str(x)   # noqa: E731
    ppo_pol, ppo_state = load_agent(args.ppo)
    dqn_pol, dqn_state = load_agent(args.dqn)
    assert ppo_pol.algo == "ppo" and dqn_pol.algo == "dqn", "--ppo must be a PPO checkpoint and --dqn a DQN one"
    # numpy copies, used exactly like the self-play opponents (and like NeuralOpponent in the game)
    ppo = freeze(ppo_pol, "ppo", sample=not args.ppo_greedy)
    dqn = freeze(dqn_pol, "dqn", epsilon=args.dqn_epsilon)

    per_block = max(1, args.matches // 4)
    plan = [("ppo_agent_p1", "PPO", "p1"), ("ppo_agent_p2", "PPO", "p2"),
            ("dqn_agent_p1", "DQN", "p1"), ("dqn_agent_p2", "DQN", "p2")]
    blocks, all_matches = [], {"PPO": [], "DQN": []}
    total = {"ppo": 0, "dqn": 0, "draw": 0, "unfinished": 0}
    by_side = {"ppo_p1": {}, "ppo_p2": {}}
    for k, (name, who, side) in enumerate(plan):
        agent, opp = (ppo, dqn) if who == "PPO" else (dqn, ppo)
        ms = play_block(agent, opp, side, per_block, args.seed + 1000 * k, args.parallel)
        c = outcome(ms, who == "PPO")
        total = add(total, c)
        ppo_side = side if who == "PPO" else ("p2" if side == "p1" else "p1")
        by_side["ppo_" + ppo_side] = add(by_side["ppo_" + ppo_side], c)
        all_matches[who] += ms
        blocks.append({"name": name, "agent": who, "side": side, "matches": len(ms), "outcome": c,
                       "distinct": len({match_key(m) for m in ms})})
        print(f"{name}: {len(ms)} matches  PPO {c['ppo']}  DQN {c['dqn']}  draws {c['draw']}  "
              f"unfinished {c['unfinished']}  ({time.time() - t0:.0f} s)")

    res = {
        "settings": {"ppo_checkpoint": rel(args.ppo), "ppo_step": ppo_state.get("global_step", ppo_state.get("step")),
                     "dqn_checkpoint": rel(args.dqn), "dqn_step": dqn_state.get("global_step", dqn_state.get("step")),
                     "matches": per_block * 4, "matches_per_block": per_block, "seed": args.seed,
                     "dqn_epsilon": args.dqn_epsilon, "ppo_sample": not args.ppo_greedy,
                     "round_seconds": 100.0, "first_to": 2},
        "overall": rates(total),
        "by_side": {k: rates(v) for k, v in by_side.items()},
        "blocks": blocks,
        "distinct_matches": sum(b["distinct"] for b in blocks),
        "style": {name: {k: v for k, v in summarize_matches(ms).items() if k in STYLE_KEYS}
                  for name, ms in all_matches.items()},
        "seconds": time.time() - t0,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "head_to_head.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    write_markdown(res, out / "head_to_head.md")
    o = res["overall"]
    print(f"\nPPO {pct(o['ppo_win_rate'])} ({o['ppo']})  DQN {pct(o['dqn_win_rate'])} ({o['dqn']})  draws "
          f"{pct(o['draw_rate'])}  of {o['matches']} matches; {res['distinct_matches']} distinct. Report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
