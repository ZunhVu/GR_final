"""Evaluation: full first-to-2 matches (100 s rounds) against fixed opponents, played in a gymnasium vector env.

Any policy with act(obs [N,47], branch_masks [N,8], deterministic) -> actions [N,3] can be evaluated, plus
baselines: "random" (uniform valid actions), "idle" (never presses anything) and "cpu" (the ScriptedCPU playing
the agent's side, i.e. the rule-based AI the RL agent is meant to beat).

Opponents are the env's scripted opponents, by name. Trained agents never play each other (or earlier agents):
each one is measured only against the same fixed scripted opponents, so PPO and DQN can be compared.
Each opponent gets exactly n_matches matches: env i of the vector env plays its share, seeded seed + i, so every
policy evaluated with the same seed meets the same opponent behaviour.

Outputs: write_report() -> eval_results.json (every metric), eval_results.csv (one row per policy x opponent),
eval_report.md (tables); log_to_tensorboard() -> scalars <prefix>/<opponent>/<metric>.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from fightenv import BRANCHES, finished_episodes, make_vec_env
from fightsim import ScriptedCPU

EVAL_OPPONENTS = ("dummy_idle", "dummy_block", "dummy_attack", "cpu", "cpu_random", "cpu_random_fast", "cpu_punisher",
                  "random")
# The best checkpoint is the one with the best mean match win rate against these
SCORE_OPPONENTS = ("cpu", "cpu_random", "dummy_block", "cpu_punisher")
AGENT_OPPONENTS = ("self_play", "policy", "curriculum")   # not evaluation opponents


def opponent_label(opponent) -> str:
    if not isinstance(opponent, str) or opponent in AGENT_OPPONENTS:
        raise ValueError(f"evaluation opponents are scripted opponents (by name), not agents: {opponent!r}")
    return opponent


# ----------------------------------------------------------------------------- baselines

class RandomPolicy:
    name = "random"
    eval_deterministic = False

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def act(self, obs, masks, deterministic=False):
        out = np.zeros((len(obs), len(BRANCHES)), dtype=np.int64)
        for i, m in enumerate(masks):
            o = 0
            for b, n in enumerate(BRANCHES):
                out[i, b] = self.rng.choice(np.flatnonzero(m[o:o + n]))
                o += n
        return out


class IdlePolicy:
    name = "idle"
    eval_deterministic = True

    def act(self, obs, masks, deterministic=True):
        return np.zeros((len(obs), len(BRANCHES)), dtype=np.int64)


class ScriptedCPUPolicy:
    """The baseline CPU plays the agent's fighter (actions are ignored by the env)."""
    name = "scripted_cpu"
    eval_deterministic = True
    controls_fighter = True

    def __init__(self, seed: int = 0):
        self.seed = seed

    def controller(self, k: int):
        return ScriptedCPU(seed=self.seed * 1000 + k + 17)

    def act(self, obs, masks, deterministic=True):
        return np.zeros((len(obs), len(BRANCHES)), dtype=np.int64)


BASELINES = {"random": RandomPolicy, "idle": IdlePolicy, "cpu": ScriptedCPUPolicy}


# ----------------------------------------------------------------------------- playing matches

def play_matches(policy, opponent: str, n_matches: int, seed: int = 0, n_parallel: int = 8,
                 deterministic: Optional[bool] = None, env_kwargs: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Play n_matches full matches against one scripted opponent (by name); one stats dict per match."""
    kw = dict(env_kwargs or {})
    kw.update(opponent=opponent_label(opponent), episode="match")
    kw.setdefault("round_seconds", 100.0)
    det = getattr(policy, "eval_deterministic", True) if deterministic is None else deterministic
    n_envs = max(1, min(n_parallel, n_matches))
    quota = np.array([n_matches // n_envs + (i < n_matches % n_envs) for i in range(n_envs)])
    envs = make_vec_env(n_envs, kw, seed=seed)
    if getattr(policy, "controls_fighter", False):
        for i, e in enumerate(envs.envs):
            e.get_wrapper_attr("set_agent_override")(policy.controller(i))
    obs, info = envs.reset(seed=seed)
    done_count = np.zeros(n_envs, dtype=int)
    results: List[Dict[str, Any]] = []
    while np.any(done_count < quota):
        acts = policy.act(obs, info["action_mask"], det)
        obs, _, term, trunc, info = envs.step(acts)
        for ep in finished_episodes(info, np.logical_or(term, trunc)):
            i = ep["env"]
            if done_count[i] < quota[i]:
                done_count[i] += 1
                results.append(ep)
    envs.close()
    return results


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def summarize_matches(ms: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(ms)
    if n == 0:
        return {}
    tot = lambda k: float(sum(m[k] for m in ms))   # noqa: E731
    rounds = tot("rounds_won") + tot("rounds_lost") + tot("rounds_drawn")
    wins = sum(m["match_winner"] == 1 for m in ms)
    att, conn = tot("attacks_started"), tot("attacks_connected")
    fu_h, fu_b = tot("fu_chances_hit"), tot("fu_chances_block")
    r = max(1.0, rounds)
    return {
        "matches": n,
        "match_win_rate": wins / n,
        "match_win_rate_ci95": list(wilson(wins, n)),
        "match_loss_rate": sum(m["match_winner"] == 0 for m in ms) / n,
        "match_draw_rate": sum(m["match_winner"] == -1 for m in ms) / n,
        "time_draws_per_match": tot("time_draws") / n,
        "double_kos_per_match": tot("double_kos") / n,
        "unfinished_matches": sum(m["match_winner"] == -2 for m in ms),
        "round_win_rate": tot("rounds_won") / r,
        "rounds_per_match": rounds / n,
        "mean_return": tot("return") / n,
        "damage_dealt_per_round": tot("damage_dealt") / r,
        "damage_taken_per_round": tot("damage_taken") / r,
        "ko_win_share": tot("ko_wins") / max(1.0, tot("rounds_won")),
        "round_seconds": tot("ticks") / r / 60.0,
        "attacks_per_round": att / r,
        "whiff_rate": 1.0 - conn / att if att else 0.0,
        "hit_share": tot("hits") / conn if conn else 0.0,
        "counter_hits_per_round": (tot("counter_hits") + tot("punish_counters")) / r,
        "blocks_per_round": tot("blocks") / r,
        "hits_taken_per_round": tot("hits_taken") / r,
        "knockdowns_per_round": tot("knockdowns") / r,
        "low_attack_share": tot("low_attacks") / att if att else 0.0,
        "follow_up_after_hit": tot("fu_used_hit") / fu_h if fu_h else 0.0,
        "follow_up_after_block": tot("fu_used_block") / fu_b if fu_b else 0.0,
    }


def evaluate_policy(policy, opponents: Sequence[Any] = EVAL_OPPONENTS, n_matches: int = 20, seed: int = 12345,
                    n_parallel: int = 8, deterministic: Optional[bool] = None,
                    env_kwargs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    per_opp = {}
    for opp in opponents:
        per_opp[opponent_label(opp)] = summarize_matches(play_matches(policy, opp, n_matches, seed, n_parallel,
                                                                      deterministic, env_kwargs))
    score_opps = [o for o in per_opp if o in SCORE_OPPONENTS] or list(per_opp)
    overall = {
        "mean_match_win_rate": float(np.mean([v["match_win_rate"] for v in per_opp.values()])),
        "mean_round_win_rate": float(np.mean([v["round_win_rate"] for v in per_opp.values()])),
        "score": float(np.mean([per_opp[o]["match_win_rate"] + 0.01 * per_opp[o]["round_win_rate"]
                                for o in score_opps])),
        "score_opponents": score_opps,
        "matches_per_opponent": n_matches,
        "seed": seed,
    }
    return {"overall": overall, "opponents": per_opp}


# ----------------------------------------------------------------------------- reporting

def log_to_tensorboard(writer, results: Dict[str, Any], step: int, prefix: str = "eval") -> None:
    for k in ("mean_match_win_rate", "mean_round_win_rate", "score"):
        writer.add_scalar(f"{prefix}/{k}", results["overall"][k], step)
    for opp, s in results["opponents"].items():
        for k, v in s.items():
            if isinstance(v, (int, float)) and k != "matches":
                writer.add_scalar(f"{prefix}/{opp}/{k}", v, step)
    writer.add_text(f"{prefix}/table", markdown_table({"agent": results}), step)


MAIN_COLUMNS = [("match_win_rate", "match win", "{:.0%}"), ("match_win_rate_ci95", "95% CI", "ci"),
                ("round_win_rate", "round win", "{:.0%}"), ("damage_dealt_per_round", "dmg dealt/rd", "{:.1f}"),
                ("damage_taken_per_round", "dmg taken/rd", "{:.1f}"), ("ko_win_share", "KO wins", "{:.0%}"),
                ("round_seconds", "round s", "{:.1f}"), ("mean_return", "return", "{:+.2f}")]
STYLE_COLUMNS = [("attacks_per_round", "attacks/rd", "{:.1f}"), ("whiff_rate", "whiff", "{:.0%}"),
                 ("hit_share", "hit (vs blocked)", "{:.0%}"), ("low_attack_share", "low share", "{:.0%}"),
                 ("blocks_per_round", "blocks/rd", "{:.1f}"), ("counter_hits_per_round", "counters/rd", "{:.1f}"),
                 ("follow_up_after_hit", "FU after hit", "{:.0%}"), ("follow_up_after_block", "FU after block", "{:.0%}")]


def _fmt(v, f: str) -> str:
    if f == "ci":
        return f"{v[0]:.0%}-{v[1]:.0%}"
    return f.format(v)


def markdown_table(named: Dict[str, Dict[str, Any]], columns=MAIN_COLUMNS) -> str:
    """named: {policy name: evaluate_policy() result}. One row per policy x opponent."""
    head = "| policy | opponent | " + " | ".join(c[1] for c in columns) + " |"
    sep = "|" + "---|" * (len(columns) + 2)
    rows = [head, sep]
    for name, res in named.items():
        for opp, s in res["opponents"].items():
            rows.append(f"| {name} | {opp} | " + " | ".join(_fmt(s[c[0]], c[2]) for c in columns) + " |")
    return "\n".join(rows)


def write_csv(named: Dict[str, Dict[str, Any]], path: Path) -> None:
    """One row per policy x opponent, every metric of summarize_matches."""
    keys: List[str] = []
    for res in named.values():
        for s in res["opponents"].values():
            keys += [k for k in s if k not in keys and k != "match_win_rate_ci95"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["policy", "opponent"] + keys + ["match_win_ci95_low", "match_win_ci95_high"])
        for name, res in named.items():
            for opp, s in res["opponents"].items():
                ci = s.get("match_win_rate_ci95", ["", ""])
                w.writerow([name, opp] + [s.get(k, "") for k in keys] + list(ci))


def write_report(named: Dict[str, Dict[str, Any]], out_dir: Path, title: str = "Evaluation") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_results.json").write_text(json.dumps(named, indent=2), encoding="utf-8")
    write_csv(named, out_dir / "eval_results.csv")
    any_res = next(iter(named.values()))
    lines = [f"# {title}", "",
             f"Full matches (first to 2 rounds, 100 s rounds), {any_res['overall']['matches_per_opponent']} matches per "
             f"opponent, seed {any_res['overall']['seed']}. Win rates are from the agent's side; the 95% CI is a "
             f"Wilson interval on the match win rate.", "",
             "## Results", "", markdown_table(named, MAIN_COLUMNS), "",
             "## Play style", "", markdown_table(named, STYLE_COLUMNS), "",
             "## Overall", "",
             "Score = mean match win rate against " + ", ".join(any_res["overall"]["score_opponents"]) + ".", "",
             "| policy | mean match win | mean round win | score |", "|---|---|---|---|"]
    for name, res in named.items():
        o = res["overall"]
        lines.append(f"| {name} | {o['mean_match_win_rate']:.0%} | {o['mean_round_win_rate']:.0%} | {o['score']:.3f} |")
    path = out_dir / "eval_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
