# GR_final: 2D Fighting Game with a Reinforcement Learning CPU

A 2D one-on-one fighting game made in Unity, built for the bachelor thesis
**"Building a Fighting Game with a Reinforcement Learning CPU"** (9 Sep 2026 – 12 Jan 2027).

The game has the core features of a traditional fighting game: walking, attacks with frame data,
blocking, hitstun, blockstun, health and rounds. It also has a rule-based **scripted CPU**, which is
the baseline and the training partner for an **RL agent** trained with Unity ML-Agents.

---

## Status

| Area | State |
|---|---|
| Movement, facing, stage walls | Done |
| Body collision (fighters can't pass through each other, the faster one pushes) | Done |
| Attack with startup / active / recovery frame data | Done (1 attack: Stab) |
| Blocking, chip damage, hitstun, blockstun, pushback | Done |
| Counter hit and punish counter | Done |
| Corner pushback (attacker is pushed when the defender is cornered) | Done |
| Fair trades (both hits on the same tick land) | Done |
| Input buffer (6 ticks) | Done |
| Extended hurtbox (the sword arm can be hit during an attack) | Done |
| Health bars with a sliding damage trail | Done |
| Rounds: 100 s timer, first to 2, KO / time out / draws, round HUD, Retry / Quit after the match | Done |
| Data-driven characters (CharacterData assets) | Done |
| Palette swap for mirror matches | Done |
| Menu → Character Select → Fight scene flow | Done |
| Two modes: **Versus** (against the scripted CPU) and **Training** (against the Dummy: no timer, health refills) | Done |
| Crouching, crouch hurtbox, crouching block, attack heights (mid / low) | Done (the low attack needs its data and animation) |
| Target combo (follow-up), knockdown | Done (code; the follow-up and knockdown animations still need drawing) |
| Match logs (setup + every input + events + stats, enough to replay a match) | Done (the replay player itself isn't written yet) |
| ML-Agents agent (FighterAgent, opponent profile, curriculum, several arenas, config) | Done (code); training scene and runs next |
| Training runs, evaluation | Planned |

---

## Requirements

- **Unity 6000.6.3f1** (Unity 6), project set up for **URP 2D**
- Packages (already in `Packages/manifest.json`): Input System, TextMeshPro, 2D Aseprite Importer
- Later, for training: the ML-Agents Unity package plus Python with `mlagents` and PyTorch

## Getting started

1. Open the project folder in Unity Hub with Unity **6000.6.3f1**.
2. Check **File → Build Profiles → Scene List**. The order should be:
   1. `Assets/Scenes/Menu`
   2. `Assets/Scenes/CharacterSelect`
   3. `Assets/Scenes/FightingScene`
3. Open **Menu**, press **Play** (Play mode), then **Play** on the menu and choose **Versus** or **Training**.

You can also press Play in **FightingScene** on its own. `MatchSetup` then uses its default characters and **Default Mode**.

## Controls

| Key | Action |
|---|---|
| **A / D** | Walk left / right |
| Hold **away from the opponent** | Block (standing block: stops mid attacks) |
| Hold **S** | Crouch (can't walk; **S + back** = crouching block, stops mids and lows) |
| **J** | Attack: the Stab while standing, the crouching attack (e.g. a low) while crouching |
| **J** again right after a Stab / low stab **hits or is blocked** | Follow-up (target combo): a heavy slash that knocks down |
| **R** / **Shift + R** | Restart the round / the whole match (testing) |
| **1 / 2 / 3** | Against the Dummy: switch it to Idle / Attack / Block |
| **Escape** | In a fight: back to Character Select |

The bindings live in `Assets/Input Systems/PlayerInput.inputactions`. The code looks up the actions by name
(**Walk**, **Attack**), so you can change the keys there freely.

## Game flow

```
Menu ──Play → Versus / Training──► CharacterSelect ──Start──► FightingScene ──match over (Versus)──► Retry (new match) / Quit (→ Menu)
 ▲   ◄────Back (nothing picked)────┘      ▲         │
 │                                        └─Escape──┘
Exit → quits the game (stops Play mode in the Editor)
```

The **mode** is chosen on the Menu: **Play** opens a page with **Versus** and **Training** (Back or Escape returns). On **Character Select**, player 1 picks a fighter, then the opponent's fighter, then Start.
The mode and picks are carried to the fight scene in `MatchSettings`.

| | **Versus** | **Training** |
|---|---|---|
| Opponent | Scripted CPU | Dummy (Idle / Attack / Block, keys 1 / 2 / 3) |
| Timer and rounds | 100 s rounds, first to 2 | None: the fight never ends (no intro, timer and round markers hidden) |
| Health | Lost for the whole round | Refills once a fighter has been free for 1 s (`refillDelayTicks` 60), or right away after a "KO" |
| Match end | Winner shown, then Retry / Quit | — (leave with **Escape**) |
| Match logs | Saved | Not saved (MatchRecorder → **Record Training** to change that) |

---

## Gameplay rules

The game runs on a fixed tick of **1/60 s**. All timing is counted in ticks (1 tick = 1 frame at 60 fps).

### Attacks
Each attack has three phases, set per attack in its `CharacterData`:

```
Stab:  startup 4 | active 3 | recovery 7   (14 ticks total)
```

- **Startup**: winding up, no hitbox yet
- **Active**: the hitbox can hit (once per swing)
- **Recovery**: pulling back, the fighter is vulnerable

The fighter can't walk, block or turn around until the attack ends.

### Hits and blocks
| Situation | Result |
|---|---|
| Defender holding back, idle, not in hitstun | **Blocked**: chip damage, blockstun, block pushback |
| Defender hit while not attacking | **Normal hit**: damage, hitstun, hit pushback |
| Defender hit during its startup or active ticks | **Counter hit**: damage × multiplier, extra hitstun |
| Defender hit during its recovery | **Punish counter**: bigger multiplier and extra stun |

- **Crouching:** hold down to crouch. A crouching fighter can't walk, uses the shorter crouch hurtbox, and its attack
  button uses the character's **crouching attacks** list. Posture can change while idle or in blockstun, not mid-attack or in hitstun.
- **Attack heights:** **Mid** attacks are blocked standing or crouching. **Low** attacks are only blocked crouching.
- **Trades:** both fighters' hits are collected before either is applied, so two attacks landing on the same tick both hit.
- **Bodies:** fighters can't walk through each other. When they press into each other, the one moving toward the other
  faster pushes the slower one back (a standing fighter is pushed at the walker's speed; equal speeds don't move).
- **Corner pushback:** if the defender is already touching the wall behind it, the attacker is pushed back instead.
- **Rounds:** each round lasts **100 seconds**. A KO wins the round. At time out, the fighter with more health
  (as a fraction of max) wins it. A double KO or equal health is a draw, and a draw gives **both** fighters the round.
  The first to **2 rounds** wins the match. After the winner is shown, a **Retry / Quit** menu appears: Retry starts a new match with the same fighters, Quit goes to the main menu. Fighters can't act during "ROUND n / FIGHT!" or after the round ends.
- **Target combo:** when an attack marked *Can Follow Up* (Stab, low stab) **connects** (hit or blocked, not a whiff), the
  character's **follow-up** can be started for the next 8 ticks by pressing attack again. It cancels the rest of the first attack
  and slides the attacker forward (0.1 units over its startup and active ticks), so it still reaches after the first hit's pushback.
  On hit it combos (window + follow-up startup ≤ the first hit's hitstun). On block there can be a gap the defender can
  use to attack or back off, and a blocked follow-up is very punishable.
- **Knockdown:** a clean hit from an attack marked *Knockdown* (the follow-up) makes the receiver fall (20 ticks), lie down (20)
  and get up (18). During all of it the fighter can't act and **can't be hit**. Falling and getting up take the receiver's own time (CharacterData, to match its animations);
  how long it lies down can be set per attack (`Knockdown Down Ticks`, 0 = the character's default), so harder knockdowns last longer.
- **Input buffer:** an Attack press is remembered for 6 ticks, so pressing slightly early (for example during blockstun) still works. One press gives one attack.

### Frame advantage log
With **Log Frame Advantage** on (RoundManager), every hit or block prints who can act first, for example:

```
P1 Myrmillo Stab Blocked: P1 Myrmillo -1 (defender busy 8, attacker busy 9)
```

`+` means the attacker is free first. `-` means the defender is free first and can punish.

### Match logs
With a **MatchRecorder** on the RoundManager's GameObject, every match is saved as a JSON file in **`MatchLogs/`**
(in the project folder, next to `Assets`; in a build, in `Application.persistentDataPath/MatchLogs`). The Console prints the path.

| Part | Contents |
|---|---|
| Header | Date, versions, `finished` / `endedBy` (match over, restart, quit), result, winner, round wins, total ticks |
| `rules` | Ticks per second, round length, rounds to win, pause lengths (all in ticks) |
| `players` | Character, controller (PlayerController / ScriptedCPU / TrainingDummy / agent), `dataHash` of its gameplay numbers, start position, and **stats**: attacks, hits, counter hits, punishes, blocks, damage dealt / taken, knockdowns, follow-ups, and per move used / hit / blocked |
| `rounds` | Start and end tick, length, winner, reason, health and positions at the end |
| `inputs` | `tick,player,moveX,attack,crouch,guard,followUp`, written only when a player's command changes |
| `events` | A readable timeline: round starts, attacks, hits, blocks, knockdowns, round and match ends, R restarts |

**Replays:** the fight is deterministic (fixed ticks, no randomness inside the fighters), so the characters plus the
`inputs` are enough to play a match again exactly: spawn the same characters, then feed each recorded command back
on its tick. The round results (health and positions) let a replay check that it came out the same.
A log only replays correctly with the **same gameplay numbers**: if a character's `dataHash` differs from the current data, the numbers were changed since.

---

## Opponents

Player 2 is the **Dummy** in Training mode and the **CPU** in Versus mode. Choose the mode on the Menu, or with **Default Mode** on `MatchSetup` when playing FightingScene directly.

### Dummy (`TrainingDummy`)
A practice opponent with a fixed behaviour. Switch its state during the fight with the number keys.
The current state is shown in the top-left corner.

| Key | State | Behaviour | Good for |
|---|---|---|---|
| **1** | **Idle** | Stands still | Testing damage and combos |
| **2** | **Attack** | Stands still and attacks again as soon as it can | Testing counter hits, trades and punishes |
| **3** | **Block** | **Guards in place** (no walking back), crouching against lows, so every attack is blocked | Testing blockstun, chip damage and frame advantage on block |

### CPU (`ScriptedCPU`)
The rule-based AI and the baseline for the RL agent. Every 8 ticks it decides: block if a nearby attack is in startup
or active (50%, crouching against lows), otherwise attack if one reaches (60%), step back or wait, otherwise walk in.
It uses both standing and **crouching attacks**. After the opponent blocks standing, it usually goes for a crouching
attack (a low), which a standing block can't stop.
It blocks the way a player does (holding back). Its random choices come from a **seed**, so an evaluation run can be repeated exactly.

---

## Project structure

```
Assets/
  Scenes/          Menu, CharacterSelect, FightingScene
  Scripts/         All game code (see Assets/Scripts/README.md)
  Data/
    Roster.asset             List of selectable characters
    Character/Myrmillo/      Myrmillo.asset (CharacterData), Myrmillo_Gold (ColorPalette)
  Prefabs/         Myrmillo (fighter), CharacterButton
  Animations/      Animator controllers and clips
  Sprites/         Characters (Aseprite files), stage and UI art
  Input Systems/   PlayerInput.inputactions (Walk, Attack)
```

## Architecture

```
CharacterRoster ──► CharacterData (one asset per character: stats, hurtbox, attacks, prefab, portrait, alt palette)

FightingScene
  MatchSetup ── spawns both prefabs, calls Fighter.Setup(data), links opponents, walls,
                controllers, health bars, and hands the fighters to RoundManager
  RoundManager ── steps every fighter each tick, applies hits, runs the round timer, KO / time out, first to 2
  RoundHUD     ── timer, rounds won, ROUND / FIGHT / K.O. / WINS text

Fighter (inherits BaseFighter)
  BaseFighter : shared rules. Receiving hits, block / counter / punish, stun, pushback, walls, facing
  Fighter     : actions. Reads commands, walks, runs attacks, finds hits, uses CharacterData

Controllers (IFighterController → FighterCommand { moveX, attack, crouch, guard })
  PlayerController : keyboard input + 6-tick buffer
  TrainingDummy    : fixed Idle / Attack / Block behaviour for testing
  ScriptedCPU      : rule-based CPU
  (planned) FighterAgent : ML-Agents policy
```

### One tick
`RoundManager.StepFighters` runs each phase for **all** fighters before starting the next phase:

```
1. ReadCommand   every controller decides (moveX, attack)
2. Advance       attacks end / start / step forward (the rules decide what's allowed)
3. CollectHits   active hitboxes touching a hurtbox are recorded, not applied
4. apply hits    ReceiveHit for every recorded hit (damage, stun, block, counter, push)
5. Move          stun countdown, facing, walking, pushback, wall clamp (the new position is only planned)
6. bodies        overlapping fighters are pushed apart (the faster one wins)
7. CommitMove    the planned positions are applied
```

This keeps the simulation **fair** (trades work, update order doesn't matter) and **deterministic**,
which repeatable RL training and evaluation rely on.

Controllers can only **ask**, through `FighterCommand`. The fighter enforces the rules, so the player,
the scripted CPU and the RL agent all play under exactly the same constraints.

---

## Adding a character

1. Make a prefab with: SpriteRenderer, Animator, Rigidbody2D, a BoxCollider2D (body width for walls),
   **Fighter**, **FighterAnimator**, **Health** (and **SpriteRecolor** if it needs palette swaps).
2. Right-click in `Assets/Data/Character` → **Create → Fighting Game → Character**. Fill in the name, portrait,
   prefab, stats, hurtbox and the **Attacks** list (frame data, hitbox, damage, stun, pushback, animation state name).
3. Add the new asset to `Assets/Data/Roster.asset`. A button appears on the select screen automatically.
4. Optional: **Create → Fighting Game → Color Palette** for mirror matches, and set it as the character's **Alt Palette**.

A character with a unique mechanic (projectile, dash…) can subclass `Fighter` and override
`OnAttackStarted`, `OnAttackTick` or `CollectHits`.

## Debugging tools

| Tool | How |
|---|---|
| Hitbox gizmos | Turn on **Gizmos** in the Game view. Green = hurtbox, light green = extended hurtbox, yellow = hitbox, red = hitbox that can hit now |
| Frame advantage log | RoundManager → **Log Frame Advantage** |
| Hit a fighter by hand | Fighter component ⋮ menu → **Debug: Receive Hit** (fill in **Debug Hit** first; hold back to test blocking) |
| Reset the round | **R** |
| Match logs | Add **MatchRecorder** to the RoundManager's GameObject. Files go to `MatchLogs/` |
| Lag handling | RoundManager → **Max Ticks Per Frame** (default 3): after a hitch the game slows down instead of jumping ahead |

The game is capped at 60 fps (`FrameRateLock`, no setup needed).

---

## Training the agent

**Python:** the conda environment `mlagents` (`D:\Setup\anaconda\miniconda\envs\mlagents`: Python 3.10, mlagents 1.2, PyTorch). **Unity:** ML-Agents 4.2.

### Training scene (one arena, then duplicate it)
1. Make a scene **Training** with the stage walls, two spawn points, a **RoundManager** and a **MatchSetup** (as in FightingScene, no UI needed).
2. Add an empty object **Agent** with **FighterAgent** (Behavior Parameters and Decision Requester come with it). Leave Behavior Type on **Default**.
3. **MatchSetup:** default P1 / P2 = Myrmillo, **P1 Agent** = Agent, tick **Agent Training Arena** and **Curriculum Opponent**.
4. Put the walls, spawns, RoundManager, MatchSetup and Agent under one parent **Arena**, then duplicate it 8–16 times, moved apart (e.g. 10 units in x), so the arenas don't overlap.

### Run
```
conda activate mlagents
cd D:\Code\GR_final
mlagents-learn config\fighter.yaml --run-id=three_moves_v1 --time-scale=20
```
Then press **Play** in Unity. Watch progress with `tensorboard --logdir results`. The trained model is `results/<run-id>/Fighter.onnx`.
The curriculum (`opponent_stage`) moves from dummy Idle → dummy Block / Attack → random-style CPU as the reward rises.

**1-move agent:** set **Move Set = One Move** on every FighterAgent and use another run id (e.g. `one_move_v1`).

### Playing against a trained agent
In FightingScene, add an Agent object, drag it into **MatchSetup → P1 Agent** (or P2 Agent), set its **Behavior Type = Inference Only**
and **Model** = the `.onnx` file. The MatchRecorder logs its matches like any other (controller `FighterAgent`).

## Roadmap

1. **Moves:** the low attack's data and animation, then a target combo (Stab / Low → follow-up) that causes a knockdown
2. **ML-Agents:** install the package, write `FighterAgent` (observations, actions, rewards), build a
   training scene without menus, support several arenas at once, switch off logging for training
3. **Experiments:** train a 1-move agent and a 3-move agent against the scripted CPU, then compare win rates over fixed seeds

## Known limitations

- The per-hit Console messages (`GameLog`) are switched off automatically while a trainer is connected; set `GameLog.Enabled` by hand otherwise.
- **Turn the MatchRecorder off for training**: with auto restart it would write a file for every one of thousands of matches.
- Sprite atlases with **Tight** packing can't be recoloured (SpriteRecolor warns and leaves those frames unchanged).
