"""Tests for the simulator, the gym env and the two algorithms. No pytest needed:

    python rl/tests/run_tests.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import traceback
from pathlib import Path

RL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL_DIR))

import numpy as np  # noqa: E402

from fightsim import (BLOCKED, COUNTER, MYRMILLO, NORMAL, Command, Match, ScriptedCPU, TrainingDummy,  # noqa: E402
                      load_character_asset)
from fightsim.data import repo_root  # noqa: E402

TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


class Fixed:
    """Sends the same command every tick (or a list, one per tick)."""

    def __init__(self, *cmds):
        self.cmds = list(cmds)
        self.t = 0

    def get_command(self, me):
        c = self.cmds[min(self.t, len(self.cmds) - 1)]
        self.t += 1
        return c


def close_match(p1_x=-0.1, p2_x=0.2):
    m = Match.create(MYRMILLO, intro_ticks=0)
    m.fighters[0].set_start(p1_x, 0.2, True)
    m.fighters[1].set_start(p2_x, 0.2, False)
    hits = []
    m.hit_applied.append(lambda h, t, d: hits.append((m.match_tick, h.attacker.name, h.attack.name, t, d)))
    m.start_match()
    return m, hits


# ----------------------------------------------------------------------------- data

@test
def asset_matches_builtin_data():
    asset = repo_root() / "Assets" / "Data" / "Character" / "Myrmillo" / "Myrmillo.asset"
    if not asset.exists():
        print("    (asset not found, skipped)")
        return
    assert load_character_asset(asset) == MYRMILLO, "Myrmillo.asset differs from fightsim.data.MYRMILLO"


@test
def parity_with_unity_match_logs():
    sys.path.insert(0, str(RL_DIR / "tests"))
    import parity
    logs = parity.default_logs()
    results = [parity.check(p) for p in logs]
    checked = [r for r in results if r is not None]
    assert checked, "no comparable match logs"
    assert all(checked), "a recorded Unity match did not replay exactly"


# ----------------------------------------------------------------------------- rules

@test
def stab_hits_on_first_active_tick():
    m, hits = close_match()
    a, b = m.fighters
    a.controller = Fixed(Command(attack=0), Command())
    for _ in range(20):
        m.step()
    assert hits and hits[0][0] == 6 and hits[0][3] == NORMAL and hits[0][4] == 4, hits   # tick 0 + 6 startup
    assert b.health.current == 96


@test
def standing_block_stops_mid_not_low():
    m, hits = close_match()
    a, b = m.fighters
    b.controller = Fixed(Command(guard=True))
    a.controller = Fixed(Command(attack=0), Command())
    for _ in range(30):
        m.step()
    assert hits[0][3] == BLOCKED and b.health.current == 99, hits    # chip damage 1
    m2, hits2 = close_match()
    a2, b2 = m2.fighters
    b2.controller = Fixed(Command(guard=True))
    a2.controller = Fixed(Command(attack=0, crouch=True), Command(crouch=True))
    for _ in range(30):
        m2.step()
    assert hits2[0][2] == "low stab" and hits2[0][3] == NORMAL, hits2
    m3, hits3 = close_match()
    a3, b3 = m3.fighters
    b3.controller = Fixed(Command(guard=True, crouch=True))
    a3.controller = Fixed(Command(attack=0, crouch=True), Command(crouch=True))
    for _ in range(30):
        m3.step()
    assert hits3[0][3] == BLOCKED, hits3


@test
def frame_advantage_of_stab():
    """Stab: -3 on block (8 blockstun vs 11 recovery left), +2 on hit (13 hitstun). RoundManager.LogAdvantage."""
    for guard, expected in ((True, -3), (False, 2)):
        m, hits = close_match()
        a, b = m.fighters
        b.controller = Fixed(Command(guard=guard))
        a.controller = Fixed(Command(attack=0), Command())
        while not hits:
            m.step()
        adv = b.stun_ticks_left - max(a.recovery_ticks_left, a.stun_ticks_left)
        assert adv == expected, (guard, adv)


@test
def follow_up_combo_knocks_down():
    m, hits = close_match()
    a, b = m.fighters
    a.controller = Fixed(*([Command(attack=0)] + [Command()] * 7 + [Command(follow_up=True)] * 5 + [Command()]))
    for _ in range(80):
        m.step()
    names = [h[2] for h in hits]
    assert names[:2] == ["stab", "heavy slash"], hits
    assert b.health.current == 100 - 4 - 15
    assert hits[1][3] in (NORMAL, COUNTER)


@test
def knocked_down_fighter_cannot_be_hit():
    m, hits = close_match()
    a, b = m.fighters
    a.controller = Fixed(*([Command(attack=0)] + [Command()] * 7 + [Command(follow_up=True)] * 5 + [Command(attack=0)]))
    saw_down = False
    for _ in range(60):
        m.step()
        if b.is_knocked_down:
            saw_down = True
            assert not b.is_hit_by(a.attack_hitbox(MYRMILLO.attacks[0]))
    assert saw_down


@test
def walls_and_bodies():
    m, _ = close_match(-1.0, 1.0)
    a, b = m.fighters
    a.controller = Fixed(Command(move_x=-1.0))
    b.controller = Fixed(Command(move_x=1.0))
    for _ in range(600):
        m.step()
    assert abs(a.x - a.min_x) < 1e-6 and abs(b.x - b.max_x) < 1e-6
    m, _ = close_match(-0.5, 0.5)
    a, b = m.fighters
    a.controller = Fixed(Command(move_x=1.0))
    b.controller = Fixed(Command(move_x=-1.0))
    for _ in range(600):
        m.step()
    assert b.x - a.x >= 2 * a.half_width - 1e-5, (a.x, b.x)


@test
def round_timer_and_match_flow():
    m = Match.create(MYRMILLO, round_seconds=1.0, intro_ticks=0, round_over_ticks=1, match_over_ticks=1)
    ends = []
    m.round_ended.append(ends.append)
    m.start_match()
    for _ in range(400):
        m.step()
    assert ends[:2] == [-1, -1], ends          # nobody hits: time-out draws, a draw gives both a round
    assert m.match_winner == -1


@test
def scripted_cpu_beats_idle_dummy():
    m = Match.create(MYRMILLO, intro_ticks=0)
    m.fighters[0].controller = ScriptedCPU(seed=3)
    m.fighters[1].controller = TrainingDummy("idle")
    ends = []
    m.round_ended.append(ends.append)
    m.start_match()
    for _ in range(6000):
        m.step()
        if ends:
            break
    assert ends == [0], ends


# ----------------------------------------------------------------------------- env

@test
def env_api_and_masks():
    from gymnasium.utils.env_checker import check_env
    from fightenv import FightingEnv, flat_mask_from_branch_mask, make_env
    check_env(FightingEnv(opponent="cpu"), skip_render_check=True)
    env = make_env(flat_actions=True, opponent="dummy_idle")
    obs, info = env.reset(seed=0)
    assert obs.shape == (47,) and info["action_mask"].shape == (8,) and info["flat_action_mask"].shape == (18,)
    assert not info["action_mask"][7], "follow-up must start masked"
    assert (flat_mask_from_branch_mask(info["action_mask"]) == info["flat_action_mask"]).all()


def walk_in_and_attack(obs) -> np.ndarray:
    """Walk forward until the stab reaches (observation 6), then press attack; follow up when possible (obs 36)."""
    if obs[36] > 0.5:
        return np.array([0, 0, 2])
    return np.array([0, 0, 1]) if obs[6] > 0.5 else np.array([1, 0, 0])


@test
def env_reward_matches_damage():
    from fightenv import FightingEnv
    env = FightingEnv(opponent="dummy_idle", round_seconds=20)
    obs, _ = env.reset(seed=1)
    total, done, st = 0.0, False, None
    while not done:
        obs, r, term, trunc, info = env.step(walk_in_and_attack(obs))
        total += r
        done = term or trunc
        st = info.get("episode_stats")
    expected = st["damage_dealt"] / 100 - st["damage_taken"] / 100 + (1 if st["round_winner"] == 1 else 0)
    assert abs(total - expected) < 1e-6, (total, st)
    assert st["round_winner"] == 1 and st["damage_dealt"] == 100, st


@test
def unblocked_hits_cost_more_than_blocked_ones():
    from types import SimpleNamespace
    from fightenv import FightingEnv
    for factor, hit, blocked in ((None, -0.06, -0.01), (1.0, -0.04, -0.01)):   # None: the default (1.5)
        kw = {} if factor is None else {"unblocked_hit_penalty": factor}
        env = FightingEnv(opponent="dummy_idle", **kw)
        env.reset(seed=1)
        got = []
        for hit_type, damage in ((NORMAL, 4), (BLOCKED, 1)):   # a stab: 4 damage, 1 chip damage when blocked
            env._step_reward = 0.0
            env._on_hit(SimpleNamespace(attacker=env.opp, target=env.me), hit_type, damage)
            got.append(env._step_reward)
        assert np.allclose(got, [hit, blocked]), (factor, got)


@test
def env_is_deterministic_with_seed():
    from fightenv import FightingEnv
    def run():
        env = FightingEnv(opponent="cpu_random")
        env.reset(seed=42)
        rng = np.random.default_rng(0)
        out = []
        for _ in range(300):
            o, r, t, tr, info = env.step(np.array([rng.integers(3), rng.integers(2), rng.integers(2)]))
            out.append(r)
            if t or tr:
                env.reset()
        return np.array(out)
    assert np.array_equal(run(), run())


@test
def match_episode_mode():
    from fightenv import FightingEnv
    env = FightingEnv(opponent="dummy_idle", episode="match", round_seconds=15)
    obs, _ = env.reset(seed=0)
    done, st = False, None
    while not done:
        obs, _, t, tr, info = env.step(walk_in_and_attack(obs))
        done = t or tr
        st = info.get("episode_stats")
    assert st["match_winner"] == 1 and st["rounds_won"] == 2, st


@test
def draw_rewards_time_out_and_double_ko():
    from fightenv import FightingEnv
    env = FightingEnv(opponent="dummy_idle", round_seconds=2)
    env.reset(seed=0)
    total, done, st = 0.0, False, None
    while not done:                                   # nobody moves: a draw by time-out
        _, r, t, tr, info = env.step(np.array([0, 0, 0]))
        total += r
        done = t or tr
        st = info.get("episode_stats")
    assert st["round_winner"] == -1 and st["time_draws"] == 1 and abs(total + 0.5) < 1e-9, (total, st)
    env = FightingEnv(opponent="dummy_idle", round_seconds=2)
    env.reset(seed=0)
    env.me.health.current = env.opp.health.current = 0   # both K.O. on the same tick
    _, r, t, _, info = env.step(np.array([0, 0, 0]))
    st = info["episode_stats"]
    assert t and st["double_kos"] == 1 and r == 0.0, (r, st)


@test
def block_dummy_counters_after_blocked_follow_up():
    from fightsim import BLOCKED, COUNTER, NORMAL, PUNISH_COUNTER
    m, hits = close_match()
    a, b = m.fighters
    # P1: stab (blocked), then the follow-up as soon as it opens (blocked too), then nothing
    a.controller = Fixed(*([Command(attack=0)] + [Command(follow_up=True)] * 14 + [Command()]))
    b.controller = TrainingDummy("block", seed=1, counter_chance=0.0, counter_follow_up_chance=1.0)
    for _ in range(90):
        m.step()
    by_b = [h for h in hits if h[1] == b.name]
    assert [h[3] for h in hits if h[1] == a.name] == [BLOCKED, BLOCKED], hits
    assert by_b and by_b[0][3] in (NORMAL, COUNTER, PUNISH_COUNTER), hits   # the dummy punished the follow-up
    assert by_b[0][3] == PUNISH_COUNTER, hits                                # it hit during the recovery
    # without the follow-up (counter_chance 0) the dummy only blocks
    m, hits = close_match()
    a, b = m.fighters
    a.controller = Fixed(Command(attack=0), *([Command()] * 80))
    b.controller = TrainingDummy("block", seed=1, counter_chance=0.0, counter_follow_up_chance=1.0)
    for _ in range(90):
        m.step()
    assert [h[1] for h in hits] == [a.name], hits


@test
def self_play_opponent_sees_its_own_side():
    import torch
    from agents.cleanrl_ppo import Agent
    from agents.selfplay import FrozenPolicy, freeze
    from fightenv import FightingEnv, PolicyController

    class Recorder:                                  # a "network" that walks in and attacks, and records what it saw
        name = "rec"

        def __init__(self):
            self.seen = []

        def act_one(self, obs, mask, rng):
            self.seen.append(obs.copy())
            return tuple(int(v) for v in walk_in_and_attack(obs))

    rec = Recorder()
    env = FightingEnv(opponent="policy", opponent_policy=rec, round_seconds=20)
    obs, _ = env.reset(seed=0)
    assert isinstance(env.opp.controller, PolicyController)
    first = None
    done = False
    while not done:
        if first is None:
            first = obs.copy()
        obs, r, t, tr, info = env.step(np.array([0, 0, 0]))   # the agent stands still
        done = t or tr
    st = info["episode_stats"]
    assert st["round_winner"] == 0 and st["damage_taken"] == 100, st   # the policy opponent won the round
    assert np.allclose(rec.seen[0], first), "at the start both sides see the same (mirrored) situation"

    # the numpy copy acts like the torch network
    from agents.cleanrl_ppo import Args, PPOPolicy
    pol = PPOPolicy(Args(hidden_size=32), torch.device("cpu"))
    fz = freeze(pol, "x")
    x = np.random.default_rng(0).standard_normal((5, 47)).astype(np.float32)
    with torch.no_grad():
        ref = pol.agent.actor(torch.as_tensor(x)).numpy()
    assert np.allclose(fz.forward(x), ref, atol=1e-5)
    assert isinstance(fz, FrozenPolicy)


@test
def curriculum_self_play_stage_uses_the_snapshot_pool():
    from fightenv import FightingEnv

    class Still:
        def __init__(self, name):
            self.name = name

        def act_one(self, obs, mask, rng):
            return 0, 0, 0

    scripted = ("dummy_idle", "dummy_block", "dummy_attack", "cpu_random", "cpu_random_fast", "cpu_punisher")
    for stage, hard in ((5, True), (4, False)):       # self-play: stage 5, or 4 without the hard stage
        env = FightingEnv(opponent="curriculum", curriculum_stage=stage, self_play_share=1.0, round_seconds=5,
                          hard_stage=hard)
        env.reset(seed=0)
        assert env.opponent_name in scripted, "an empty pool falls back to the scripted opponents"
        env.set_self_play_pool([Still("a"), Still("b")], latest_share=0.5)
        names = set()
        for k in range(30):
            env.reset(seed=k)
            names.add(env.opponent_name)
        assert names == {"self_latest", "self_past"}, names


@test
def curriculum_stages_play_their_opponents():
    from fightenv import FightingEnv
    expected = {0: {"dummy_idle"}, 1: {"dummy_attack"}, 2: {"dummy_block"}, 3: {"cpu_random"}}
    for stage, names_expected in expected.items():
        env = FightingEnv(opponent="curriculum", curriculum_stage=stage, earlier_stage_chance=0.0)
        names = set()
        for k in range(20):
            env.reset(seed=k)
            names.add(env.opponent_name)
        assert names == names_expected, (stage, names)
        assert env.match.round_seconds == (30.0, 45.0, 45.0, 100.0)[stage], (stage, env.match.round_seconds)
    env = FightingEnv(opponent="curriculum", curriculum_stage=2)     # 10%: an earlier stage (idle or attack dummy)
    names = set()
    for k in range(200):
        env.reset(seed=k)
        names.add(env.opponent_name)
    assert names == {"dummy_idle", "dummy_attack", "dummy_block"}, names


@test
def curriculum_hard_stage_plays_the_hard_cpus():
    from fightenv import FightingEnv
    env = FightingEnv(opponent="curriculum", curriculum_stage=4, earlier_stage_chance=0.0, round_seconds=5)
    names = set()
    for k in range(40):
        env.reset(seed=k)
        names.add(env.opponent_name)
    assert names == {"cpu_punisher", "cpu_random_fast", "cpu_random"}, names
    fast = env._opponent("cpu_random_fast")
    for _ in range(20):
        fast.randomize_personality()
        assert 2 <= fast.p.reaction_ticks <= 6


@test
def punisher_beats_the_scripted_cpu():
    from fightenv import FightingEnv
    from fightsim import PunisherCPU
    env = FightingEnv(opponent="cpu", episode="round", round_seconds=60)
    env.set_agent_override(PunisherCPU(seed=5))
    wins = 0
    for k in range(20):
        env.reset(seed=k)
        done = False
        while not done:
            _, _, te, tr, info = env.step((0, 0, 0))
            done = te or tr
        wins += info["episode_stats"]["round_winner"] == 1
    assert wins >= 12, wins


@test
def curriculum_hard_stage_has_a_round_limit_and_self_play_starts_after_it():
    from agents.common import Curriculum
    cur = Curriculum(thresholds=(0.0, 0.0, 0.0, 0.0, 9.0), min_lesson_length=(1, 1, 1, 1, 1),
                     max_lesson_length=(0, 0, 0, 0, 30), window=1)
    for _ in range(4):
        cur.add(1.0)
    assert cur.stage == 4 and not cur.forced
    for k in range(29):
        assert not cur.add(-1.0)                 # far below the threshold
    assert cur.add(-1.0) and cur.stage == 5 and cur.forced and cur.final
    import train as train_mod
    for extra, sp_stage, n in (([], 5, 5), (["--no-hard-stage"], 4, 4)):
        run = train_mod.TrainingRun(train_mod.parse_args(["--algo", "ppo", "--runs-dir", tempfile.mkdtemp(),
                                                          *extra]), None, {})
        cur = run.curriculum
        assert run.self_play.start_stage == sp_stage and len(cur.thresholds) == n
        assert len(cur.round_seconds) == n + 1
        assert cur.thresholds[:4] == [1.5, 0.8, 0.8, 1.0] and cur.min_lesson[:4] == [200, 500, 500, 500]
        assert cur.round_seconds[:3] == [30.0, 45.0, 45.0], cur.round_seconds
        run.writer.close()


@test
def evaluation_never_plays_another_agent():
    from agents.evaluation import EVAL_OPPONENTS, RandomPolicy, evaluate_policy, play_matches
    from agents.selfplay import freeze
    from agents.cleanrl_ppo import Args, PPOPolicy
    import torch
    assert "cpu_punisher" in EVAL_OPPONENTS and "cpu_random_fast" in EVAL_OPPONENTS
    other = freeze(PPOPolicy(Args(hidden_size=16), torch.device("cpu")), "other_agent")
    for bad in (other, "policy", "self_play"):
        try:
            play_matches(RandomPolicy(), bad, 1)
        except ValueError:
            continue
        raise AssertionError(f"evaluation played against {bad!r}")
    res = evaluate_policy(RandomPolicy(), ("cpu_punisher",), 1)
    assert list(res["opponents"]) == ["cpu_punisher"]
    import train as train_mod
    assert not hasattr(train_mod, "load_refs") and "--ref-agents" not in train_mod.parse_args.__code__.co_consts


# ----------------------------------------------------------------------------- gymnasium plumbing

@test
def gymnasium_make_and_vector_env():
    import gymnasium as gym
    from gymnasium.utils.env_checker import check_env
    import fightenv
    env = gym.make("FightingGame-v0", opponent="cpu")
    check_env(env.unwrapped, skip_render_check=True)
    assert env.action_space == gym.spaces.MultiDiscrete([3, 2, 3])
    flat = gym.make("FightingGameFlat-v0", opponent="cpu")
    assert flat.action_space == gym.spaces.Discrete(18)
    flat.reset(seed=0)
    flat.step(17)
    # vector env: SAME_STEP autoreset, episode return from RecordEpisodeStatistics == sum of rewards
    envs = fightenv.make_vec_env(3, {"opponent": "dummy_idle", "round_seconds": 3}, seed=0)
    envs.call("set_curriculum", 2, 10.0)          # configuration calls reach the env through the wrappers
    obs, info = envs.reset(seed=0)
    assert obs.shape == (3, 47) and info["action_mask"].shape == (3, 8)
    rng = np.random.default_rng(0)
    ret, eps = np.zeros(3), []
    for _ in range(200):
        obs, r, te, tr, info = envs.step(rng.integers(0, [3, 2, 2], size=(3, 3)))
        ret += r
        for ep in fightenv.finished_episodes(info, te | tr):
            assert abs(ep["return"] - ret[ep["env"]]) < 1e-5, (ep, ret)
            assert ep["length"] == ep["decisions"] and ep["opponent"] == "dummy_idle"
            ret[ep["env"]] = 0.0
            eps.append(ep)
    assert len(eps) >= 3, len(eps)
    envs.close()


@test
def evaluation_plays_exactly_n_matches():
    from agents.evaluation import IdlePolicy, ScriptedCPUPolicy, evaluate_policy, play_matches
    ms = play_matches(IdlePolicy(), "dummy_idle", 5, seed=3, n_parallel=3)
    assert len(ms) == 5 and all(m["match_winner"] in (-1, 0, 1) for m in ms)
    res = evaluate_policy(ScriptedCPUPolicy(), ["dummy_idle"], 4, seed=1, n_parallel=2)
    s = res["opponents"]["dummy_idle"]
    assert s["matches"] == 4 and s["match_win_rate"] == 1.0, s     # the CPU beats a dummy that never moves


# ----------------------------------------------------------------------------- algorithms

@test
def ppo_masking_never_picks_invalid_follow_up():
    import torch
    from agents.cleanrl_ppo import Agent
    torch.manual_seed(0)
    agent = Agent(hidden=32)
    with torch.no_grad():
        agent.actor[-1].bias[5 + 2] = 50.0      # make "follow-up" by far the most likely attack choice
    x = torch.randn(4096, 47)
    masks = torch.ones(4096, 8, dtype=torch.bool)
    masks[:, 7] = False                          # ...but unavailable
    with torch.no_grad():
        a, logp, ent, _ = agent.get_action_and_value(x, invalid_action_masks=masks)
        greedy = agent.get_greedy_action(x, masks)
    assert (a[:, 2] != 2).all() and (greedy[:, 2] != 2).all()
    assert torch.isfinite(logp).all() and torch.isfinite(ent).all()
    with torch.no_grad():
        a2, _, _, _ = agent.get_action_and_value(x, invalid_action_masks=torch.ones(4096, 8, dtype=torch.bool))
    assert (a2[:, 2] == 2).float().mean() > 0.99   # allowed again once available



@test
def dqn_and_ppo_train_briefly_and_reload():
    import torch
    import train as train_mod
    from agents import load_agent
    with tempfile.TemporaryDirectory() as d:
        for algo, extra in (("dqn", ["--set", "learning_starts=200", "--set", "batch_size=64"]),
                            ("ppo", ["--set", "num_steps=64", "--set", "num_minibatches=2"])):
            envs = "1" if algo == "dqn" else "2"   # CleanRL's DQN supports one env
            rc = train_mod.main(["--algo", algo, "--total-steps", "1024", "--num-envs", envs, "--runs-dir", d,
                                 "--run-name", f"t_{algo}", "--device", "cpu", "--eval-interval", "512",
                                 "--eval-matches", "1", "--eval-opponents", "dummy_idle", "--final-eval-matches", "1",
                                 "--final-eval-opponents", "dummy_idle", "--log-interval", "256",
                                 "--checkpoint-interval", "512", *extra])
            assert rc == 0
            run = Path(d) / f"t_{algo}"
            for f in ("config.json", "train.log", "progress.csv", "summary.json", "eval/eval_history.csv",
                      "eval/eval_step_512.json", "final_eval/eval_report.md", "final_eval/eval_results.json",
                      "final_eval/eval_results.csv", "checkpoints/final.pt", "checkpoints/best.pt"):
                assert (run / f).exists(), f"{algo}: missing {f}"
            assert list((run / "tb").glob("events.out.tfevents.*")), "no TensorBoard events"
            import csv
            rows = list(csv.DictReader(open(run / "progress.csv", encoding="utf-8")))
            assert len(rows) >= 2 and rows[-1]["step"] == "1024" and rows[-1]["stage"] != "", rows[-1]
            evals = list(csv.DictReader(open(run / "eval" / "eval_history.csv", encoding="utf-8")))
            assert [e["step"] for e in evals] == ["512", "1024"] and "match_win_dummy_idle" in evals[0], evals
            report = (run / "final_eval" / "eval_report.md").read_text(encoding="utf-8")
            assert "agent:" not in report, "an agent played another agent"
            agent, _ = load_agent(run / "checkpoints" / "final.pt")
            a = agent.act(np.zeros((2, 47), np.float32), np.ones((2, 8), bool))
            assert a.shape == (2, 3)
            for h in list(__import__("logging").getLogger(f"fight_rl.t_{algo}").handlers):
                h.close()
        del torch



@test
def hpsearch_plan_builds_valid_settings():
    import hpsearch
    from agents import CONFIGS
    from agents.cleanrl_dqn import QNetwork
    for algo in ("ppo", "dqn"):
        plan = hpsearch.make_plan(algo, 30, seed=1)
        assert plan == hpsearch.make_plan(algo, 30, seed=1), "the plan must be reproducible"
        assert len({str(sorted(p.items())) for p in plan}) == len(plan), "duplicate trials"
        d = hpsearch.to_settings(algo, plan[0])
        cfg = CONFIGS[algo](**d)   # trial 0 = the current defaults
        assert all(getattr(cfg, k) == getattr(CONFIGS[algo](), k) for k in d), d
        for params in plan:
            s = hpsearch.to_settings(algo, params)
            cfg = CONFIGS[algo](**s)
            if algo == "ppo":
                assert (cfg.num_envs * cfg.num_steps) % cfg.num_minibatches == 0, s
            else:
                net = QNetwork(hidden_sizes=cfg.hidden_sizes)
                assert net(__import__("torch").zeros(2, 47)).shape == (2, 18)


@test
def stop_at_step_ends_early_with_the_full_schedule():
    import train as train_mod
    with tempfile.TemporaryDirectory() as d:
        rc = train_mod.main(["--algo", "dqn", "--total-steps", "100000", "--stop-at-step", "600", "--runs-dir", d,
                             "--run-name", "t_stop", "--device", "cpu", "--eval-interval", "0", "--log-interval", "200",
                             "--final-eval-matches", "1", "--final-eval-opponents", "dummy_idle",
                             "--final-eval-baselines", "", "--no-final-eval-best", "--set", "hidden_sizes=32,32"])
        assert rc == 0
        run = Path(d) / "t_stop"
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        assert summary["steps"] == 600, summary["steps"]
        import csv
        rows = list(csv.DictReader(open(run / "progress.csv", encoding="utf-8")))
        eps = float(rows[-1]["epsilon"])   # epsilon follows the 100k-step schedule, not a 600-step one
        assert eps > 0.9, eps
        results = json.loads((run / "final_eval" / "eval_results.json").read_text(encoding="utf-8"))
        assert list(results) == ["dqn (final)"], list(results)
        for h in list(__import__("logging").getLogger("fight_rl.t_stop").handlers):
            h.close()


def main() -> int:
    failed = 0
    for fn in TESTS:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL  {fn.__name__}")
            traceback.print_exc()
    print(f"\n{len(TESTS) - failed}/{len(TESTS)} tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
