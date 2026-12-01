"""Evaluate trained agents (and baselines) in full matches, write a report and TensorBoard scalars.

    python rl/evaluate.py --checkpoint rl/runs/ppo_v1/checkpoints/best.pt --baseline random --baseline cpu
    python rl/evaluate.py --checkpoint A.pt --checkpoint B.pt --matches 100 --out rl/eval_reports/ppo_vs_dqn
    python rl/evaluate.py --checkpoint A.pt --checkpoint B.pt --vs ppo=A.pt --vs dqn=B.pt   (agents vs agents)

Output (in --out, default: next to the first checkpoint's run, in eval_<timestamp>/):
    eval_results.json   every metric for every policy x opponent
    eval_report.md      tables: results, play style, overall
    tb/                 TensorBoard scalars eval/<policy>/<opponent>/<metric>
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

RL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RL_DIR))

from torch.utils.tensorboard import SummaryWriter  # noqa: E402

from agents import load_agent  # noqa: E402
from agents.evaluation import BASELINES, EVAL_OPPONENTS, evaluate_policy, log_to_tensorboard, write_report  # noqa: E402
from agents.selfplay import freeze  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", action="append", default=[], help="a .pt file from train.py (repeatable)")
    p.add_argument("--baseline", action="append", default=[], choices=sorted(BASELINES), help="repeatable")
    p.add_argument("--opponents", default=",".join(EVAL_OPPONENTS))
    p.add_argument("--vs", action="append", default=[], metavar="NAME=CHECKPOINT",
                   help="also play against this trained agent (repeatable); shows up as agent:NAME")
    p.add_argument("--vs-epsilon", type=float, default=0.0,
                   help="random actions of --vs DQN agents (greedy vs greedy DQN replays the same match every time)")
    p.add_argument("--matches", type=int, default=50, help="matches per opponent")
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--deterministic", choices=("auto", "yes", "no"), default="auto",
                   help="auto: greedy for DQN, sampled for PPO")
    p.add_argument("--parallel", type=int, default=8, help="matches played side by side (batched inference)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    if not a.checkpoint and not a.baseline:
        p.error("give at least one --checkpoint or --baseline")

    det = None if a.deterministic == "auto" else a.deterministic == "yes"
    opps = [o for o in a.opponents.split(",") if o]
    for item in a.vs:
        vname, _, vpath = item.partition("=")
        vpolicy, vstate = load_agent(vpath, "cpu")
        opps.append(freeze(vpolicy, vname, vstate.get("step", 0), epsilon=a.vs_epsilon))
    if a.out:
        out = Path(a.out)
    elif a.checkpoint:
        out = Path(a.checkpoint[0]).resolve().parent.parent / f"eval_{time.strftime('%Y%m%d_%H%M%S')}"
    else:
        out = RL_DIR / "eval_reports" / f"eval_{time.strftime('%Y%m%d_%H%M%S')}"
    writer = SummaryWriter(str(out / "tb"))

    named = {}
    for ck in a.checkpoint:
        agent, state = load_agent(ck, a.device)
        env = state.get("env", {})
        ek = {k: v for k, v in env.items()
              if k in ("decision_period", "move_set", "observe_profile", "reset_profile_each_round", "agent_side")}
        # always the current MDP and opponents (an older checkpoint may have been trained with other rewards)
        name = f"{state['algo']}:{state.get('run', Path(ck).parent.parent.name)}/{Path(ck).stem}@{state.get('step', 0):,}"
        t0 = time.time()
        named[name] = evaluate_policy(agent, opps, a.matches, a.seed, a.parallel, det, ek)
        print(f"{name}: score {named[name]['overall']['score']:.3f} ({time.time() - t0:.0f} s)")
    for b in a.baseline:
        name = f"baseline: {b}"
        named[name] = evaluate_policy(BASELINES[b](), opps, a.matches, a.seed, a.parallel, det)
        print(f"{name}: score {named[name]['overall']['score']:.3f}")

    for i, (name, res) in enumerate(named.items()):
        log_to_tensorboard(writer, res, 0, prefix=f"eval/{name.replace(':', '_').replace(' ', '_')}")
    report = write_report(named, out, title="Evaluation")
    writer.add_text("eval/report", report.read_text(encoding="utf-8"), 0)
    writer.close()
    print(report.read_text(encoding="utf-8"))
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
