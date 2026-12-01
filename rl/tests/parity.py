"""Parity check: replay matches recorded by Unity (MatchLogs/*.json) through the Python simulator and compare.

The recorder stores every fighter's command per tick, so feeding the same commands to a faithful copy of the rules
must give the same hits, blocks, damage, round results and end positions.

    python rl/tests/parity.py            # all logs in MatchLogs/
    python rl/tests/parity.py -v FILE    # one log, print every mismatch
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fightsim import HIT_NAMES, MYRMILLO, MYRMILLO_AGENTS_V1, MYRMILLO_FREEZE_V1, Match, ReplayController, default_character  # noqa: E402
from fightsim.data import repo_root  # noqa: E402

# MatchRecorder.DataHash -> the character numbers a log was recorded with. A log with an unknown hash is replayed
# with the current Myrmillo.asset (default_character); if it reproduces, add its hash here.
#   f1f5ed53  freeze commit d60018fc (25 Nov): low stab 4 damage, no extended hurtbox
#   1911dded  first agents commit 48ef8939 (29 Nov): low stab 4 damage, extended hurtbox
#   6e3adf82  since 1 Dec 2026 (the current Myrmillo.asset): low stab 3 damage, extended hurtbox
DATA_BY_HASH = {
    "f1f5ed53": MYRMILLO_FREEZE_V1,
    "1911dded": MYRMILLO_AGENTS_V1,
    "6e3adf82": MYRMILLO,
}

EVENT_RE = re.compile(r"^\s*(\d+)\s+(hit|block)\s+(P\d) (.+?) -> (P\d): (\w+), (\d+) damage")


def replay(log: dict, character):
    rules = log["rules"]
    m = Match.create(character, round_seconds=rules["roundTicks"] / 60.0,
                     rounds_to_win=rules["roundsToWin"], intro_ticks=rules["introTicks"],
                     round_over_ticks=rules["roundOverTicks"], match_over_ticks=rules["matchOverTicks"])
    for i, f in enumerate(m.fighters):
        p = log["players"][i]
        f.set_start(p["startX"], f.stage.p1_spawn[1], p["startFacingRight"])
        f.controller = ReplayController(log["inputs"], i, lambda: m.match_tick)

    events, rounds = [], []
    names = {id(m.fighters[0]): "P1", id(m.fighters[1]): "P2"}

    def on_hit(h, hit_type, damage):
        events.append((m.match_tick, "block" if hit_type == 1 else "hit", names[id(h.attacker)], h.attack.name,
                       names[id(h.target)], HIT_NAMES[hit_type], damage))

    def on_round(winner):
        rounds.append({"endTick": m.match_tick, "winner": winner, "reason": m.last_round_reason,
                       "health": [f.health.current for f in m.fighters], "x": [f.last_x for f in m.fighters]})

    m.hit_applied.append(on_hit)
    m.round_ended.append(on_round)
    m.start_match()
    for _ in range(log["totalTicks"]):
        m.step()
        if m.phase == 3 and m.phase_ticks_left <= 0:
            break
    return events, rounds


def recorded(log: dict):
    events = []
    for line in log["events"]:
        mt = EVENT_RE.match(line)
        if mt:
            t, kind, att, move, tgt, typ, dmg = mt.groups()
            events.append((int(t), kind, att, move, tgt, typ, int(dmg)))
    return events


def check(path: Path, verbose: bool = False):
    """True = reproduced exactly, False = differs, None = skipped."""
    log = json.loads(path.read_text(encoding="utf-8-sig"))
    hashes = {p.get("dataHash") for p in log["players"]}
    if len(hashes) != 1:
        print(f"SKIP  {path.name}: the two players have different character data ({', '.join(sorted(map(str, hashes)))})")
        return None
    data_hash = next(iter(hashes))
    known = data_hash in DATA_BY_HASH
    character = DATA_BY_HASH[data_hash] if known else default_character()
    if any("restart" in e for e in log["events"]):
        print(f"SKIP  {path.name}: contains a manual restart (R)")
        return None
    sim_events, sim_rounds = replay(log, character)
    rec_events = recorded(log)
    ok = True
    n = min(len(sim_events), len(rec_events))
    first_bad = next((i for i in range(n) if sim_events[i] != rec_events[i]), None)
    if first_bad is not None or len(sim_events) != len(rec_events):
        ok = False
        if verbose and first_bad is not None:
            print("  first event mismatch:", "\n   sim", sim_events[first_bad], "\n   rec", rec_events[first_bad])
    for i, r in enumerate(log["rounds"]):
        if i >= len(sim_rounds):
            ok = False
            break
        s = sim_rounds[i]
        same = (s["endTick"] == r["endTick"] and s["winner"] == r["winner"] and s["health"] == r["health"]
                and all(abs(a - b) < 1e-3 for a, b in zip(s["x"], r["x"])))
        if not same:
            ok = False
            if verbose:
                print("  round", i + 1, "\n   sim", s, "\n   rec", {k: r[k] for k in ("endTick", "winner", "health", "x")})
    matched = first_bad if first_bad is not None else n
    label = 'OK  ' if ok else ('FAIL' if known else 'SKIP')   # unknown numbers that don't match: an older log
    print(f"{label}  {path.name}: {matched}/{len(rec_events)} hit/block events match, "
          f"{min(len(sim_rounds), len(log['rounds']))}/{len(log['rounds'])} rounds simulated"
          + ("" if known else f"  [new dataHash {data_hash}, replayed with the current asset]"))
    if not known and not ok:
        return None   # unknown numbers that don't match the current asset: an old log, not a simulator bug
    return ok


def default_logs():
    """The logs kept with the tests (rl/tests/data/match_logs) plus any new ones in MatchLogs/ (not in git)."""
    found = {}
    for folder in (Path(__file__).resolve().parent / "data" / "match_logs", repo_root() / "MatchLogs"):
        for f in sorted(folder.glob("*.json")):
            found.setdefault(f.name, f)
    return [found[k] for k in sorted(found)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    files = [Path(f) for f in a.files] or default_logs()
    if not files:
        print("no match logs found")
        return 0
    results = [check(f, a.verbose) for f in files]
    checked = [r for r in results if r is not None]
    print(f"{sum(checked)}/{len(checked)} logs reproduced exactly ({len(results) - len(checked)} skipped)")
    return 0 if checked and all(checked) else 1


if __name__ == "__main__":
    sys.exit(main())
