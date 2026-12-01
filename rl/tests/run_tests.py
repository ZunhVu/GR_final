"""Tests for the simulator, the gym env and the two algorithms. No pytest needed:

    python rl/tests/run_tests.py
"""
from __future__ import annotations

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
def curriculum_stage_3_uses_the_snapshot_pool():
    from fightenv import FightingEnv

    class Still:
        name = "still"

        def act_one(self, obs, mask, rng):
            return 0, 0, 0

    env = FightingEnv(opponent="curriculum", curriculum_stage=3, self_play_share=1.0, round_seconds=5)
    env.reset(seed=0)
    assert env.opponent_name in ("dummy_idle", "dummy_block", "dummy_attack", "cpu_random"), \
        "an empty pool falls back to the scripted opponents"
    env.set_self_play_pool([Still(), Still()], latest_share=0.5)
    names = set()
    for k in range(30):
        env.reset(seed=k)
        names.add(env.opponent_name)
    assert names == {"self_latest", "self_past"}, names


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
            for f in ("config.json", "train.log", "summary.json", "final_eval/eval_report.md",
                      "checkpoints/final.pt", "checkpoints/best.pt"):
                assert (run / f).exists(), f"{algo}: missing {f}"
            assert list((run / "tb").glob("events.out.tfevents.*")), "no TensorBoard events"
            agent, _ = load_agent(run / "checkpoints" / "final.pt")
            a = agent.act(np.zeros((2, 47), np.float32), np.ones((2, 8), bool))
            assert a.shape == (2, 3)
            for h in list(__import__("logging").getLogger(f"fight_rl.t_{algo}").handlers):
                h.close()
        del torch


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
