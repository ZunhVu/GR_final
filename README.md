# GR_final: 2D Fighting Game with a Reinforcement Learning CPU

A 2D one-on-one fighting game made in Unity, built for the bachelor thesis
**"Building a Fighting Game with a Reinforcement Learning CPU"** (9 Sep 2026 – 12 Jan 2027).

The game has the core features of a traditional fighting game: walking, attacks with frame data,
blocking, hitstun, blockstun, health and rounds. It also has a rule-based **scripted CPU**, which is
the baseline for the **RL agents**: PPO and DQN, trained in Python on a tick-for-tick copy of the game (`rl/`) and
playable in the game as opponents.

---

## Status

| Area | State |
|---|---|
| Movement, facing, stage walls | Done |
| Body collision (fighters can't pass through each other, the faster one pushes) | Done |
| Attack with startup / active / recovery frame data | Done (3 attacks: Stab, Low Stab, Heavy Slash follow-up) |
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
| Two modes: **Versus** (Player, scripted CPU, PPO or DQN agent on either side) and **Training** (against the Dummy: no timer, health refills) | Done |
| Crouching, crouch hurtbox, crouching block, attack heights (mid / low) | Done |
| Target combo (follow-up), knockdown (fall, lie down, get up) | Done |
| Match logs (setup + every input + events + stats, enough to replay a match) | Done |
| Replays (Play → Replays: the saved matches newest first, Watch / Delete / Delete All; pause and continue during a replay) | Done (17–18 Dec): the Replays page is built in the Menu scene |
| Music and sound effects (`SoundManager`, files in `Assets/Resources/Sounds`) | Done (14 Dec) |
| Pause menu (Escape: freeze, Continue / Character Select / Main Menu, music and effects volume) | Done (17 Dec) |
| RL agents: PPO and DQN (CleanRL) on a gymnasium env, curriculum, self-play, evaluation, TensorBoard (`rl/`) | Done |
| Hyperparameter search (random search, `rl/hpsearch.py`) | Done (8 Dec): the best settings are now the defaults |
| Training runs | In the game: `ppo_v3_3m` / `dqn_v3_3m` (18 Dec), 3M steps each with the six-stage curriculum, the 1.5× penalty on unblocked hits and the tuned settings. Before them: `ppo_v3` / `dqn_v3` (the same, 2M steps) and `ppo_v2_tuned` / `dqn_v2_tuned` (2M steps, old reward and curriculum). One seed each (seed 1, also the seed the search used; results in `rl/README.md` → Current agents). No runs with other seeds are planned |
| Evaluation against the 8 scripted opponents (`rl/evaluate.py`, also run at the end of every training run) | Done |
| PPO vs DQN head-to-head (`rl/head_to_head.py`, evaluation only: agents still never train against each other) | Done. Agents in the game (18 Dec): **DQN won 68% of 200 matches** (95% CI 61–74%). Tuned agents (17 Dec): DQN won 200 of 200 |
| Trained agents in the game (PPO / DQN controller for either side, Inference Engine) | Done |
| Unity ML-Agents path | Removed (2 Dec): training runs in Python instead. In git history up to commit `d0f61763` |

---

## Requirements

- **Unity 6000.6.3f1** (Unity 6), project set up for **URP 2D**
- Packages (already in `Packages/manifest.json`): Input System, TextMeshPro, 2D Aseprite Importer
- For the agents (also in `Packages/manifest.json`): Inference Engine 2.6 (runs the trained networks)
- For training: Python 3.10 with PyTorch, gymnasium and TensorBoard (`rl/requirements.txt`; the `mlagents` conda env has them)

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
| **Forward + J** right after a Stab / low stab **hits or is blocked** | Follow-up (target combo): a heavy slash that knocks down. **J** alone there gives another normal attack (e.g. a second low with S + J) |
| **R** / **Shift + R** | Restart the round / the whole match (testing) |
| **1 / 2 / 3** | Against the Dummy: switch it to Idle / Attack / Block |
| **Escape** (gamepad: **Start**) | In a fight: the pause menu (Continue, Character Select, Main Menu, music and effects volume) |

Players can change **Right, Left, Crouch and Light Attack** on the main menu's **Controls** page (Change Layout → click a key box → press the new key → Save); their keys are saved in PlayerPrefs and loaded before every fight. Block, crouching block and the follow-up follow from those (back, crouch + back, forward + attack).
The default bindings live in `Assets/Input Systems/PlayerInput.inputactions`. The code looks up the actions by name
(**Walk**, **Light Attack**), so you can change the keys there freely, but not the action names. **Heavy Attack** (K) exists but does nothing yet.

## Game flow

```
Menu ──Play → Versus / Training──► CharacterSelect ──Start──► FightingScene ──match over (Versus)──► Retry (new match) / Quit (→ Menu)
 ▲   ◄────Back (nothing picked)────┘      ▲         │
 │                                        └─Escape → pause menu → Character Select──┘
Menu ──Play → Replays → Watch──► FightingScene (replay) ──end / pause menu → Main Menu──► Menu (Replays page)
Exit → quits the game (stops Play mode in the Editor)
```

The **mode** is chosen on the Menu: **Play** opens a page with **Versus**, **Training** and **Replays** (Back or Escape returns); **Options** opens a page with the music and effects volume (the same settings as the pause menu); **Controls** shows the keys and lets the player change them; **Replays** lists the saved matches, newest first (date, characters, controllers, result), to watch again or delete. On **Character Select**, player 1 picks a fighter, then the opponent's fighter, then Start. In Versus, a button under each side chooses its controller: Player, Scripted CPU, PPO agent or DQN agent (only one side can be the Player).
The mode and picks are carried to the fight scene in `MatchSettings`.

| | **Versus** | **Training** |
|---|---|---|
| Opponent | Scripted CPU (default), PPO agent or DQN agent | Dummy (Idle / Attack / Block, keys 1 / 2 / 3) |
| Timer and rounds | 100 s rounds, first to 2 | None: the fight never ends (no intro, timer and round markers hidden) |
| Health | Lost for the whole round | Refills once a fighter has been free for 1 s (`refillDelayTicks` 60), or right away after a "KO" |
| Match end | Winner shown, then Retry / Quit | — (leave through the pause menu, **Escape**) |
| Match logs | Saved | Not saved (MatchRecorder → **Record Training** to change that) |

---

## Gameplay rules

The game runs on a fixed tick of **1/60 s**. All timing is counted in ticks (1 tick = 1 frame at 60 fps).

### Attacks
Each attack has three phases, set per attack in its `CharacterData`:

```
Stab:          startup 6 | active 3 | recovery 9    (18 ticks total)   mid, 4 damage
Low Stab:      startup 5 | active 2 | recovery 7    (14 ticks total)   low, 3 damage
Heavy Slash:   startup 4 | active 3 | recovery 20   (27 ticks total)   follow-up, 15 damage, knockdown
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
  character's **follow-up** can be started for the next 8 ticks with **forward + attack** (attack alone gives another normal
  attack, which waits for the first one to end; down-forward + attack is the crouching attack). It cancels the rest of the first attack
  and slides the attacker forward (0.1 units over its startup and active ticks), so it still reaches after the first hit's pushback.
  On hit it combos (window + follow-up startup ≤ the first hit's hitstun). On block there can be a gap the defender can
  use to attack or back off, and a blocked follow-up is very punishable.
- **Knockdown:** a clean hit from an attack marked *Knockdown* (the follow-up) makes the receiver fall (20 ticks), lie down (20)
  and get up (18). During all of it the fighter can't act and **can't be hit**. Falling and getting up take the receiver's own time (CharacterData, to match its animations);
  how long it lies down can be set per attack (`Knockdown Down Ticks`, 0 = the character's default), so harder knockdowns last longer.
- **Input buffer:** an Attack press is remembered for 6 ticks, so pressing slightly early (for example during blockstun or recovery) still works. One press gives one attack. Whether forward was held is read at the press and kept with it, so a forward + attack press stays a follow-up request and a plain press stays a normal attack.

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

The game does this on the **Replays** page (Play → Replays; `ReplayMenu`, `ReplaySession`, `ReplayPlayer`): both sides get a
`ReplayController` that returns the recorded command on each tick, the rules come from the log, round restarts (R)
happen on the recorded tick, and at the end the replay says whether every round came out the same (winner and health).
Logs recorded with older character numbers are marked "(older version)" in the list and may not play out the same.
Deleting a match in the **Editor** moves its log to `MatchLogs/deleted/` (the logs are the playtest data, and
`MatchLogs/` is not in git); in a build it is deleted for good.

---

## Opponents

Player 2 is the **Dummy** in Training mode. In Versus mode each side is the Player, the **CPU** or a trained **agent** (see [Playing against a trained agent](#playing-against-a-trained-agent)). Choose the mode on the Menu, or with **Default Mode** on `MatchSetup` when playing FightingScene directly.

### Dummy (`TrainingDummy`)
A practice opponent with a fixed behaviour. Switch its state during the fight with the number keys.
The current state is shown in the top-left corner.

| Key | State | Behaviour | Good for |
|---|---|---|---|
| **1** | **Idle** | Stands still | Testing damage and combos |
| **2** | **Attack** | Stands still and attacks again as soon as it can | Testing counter hits, trades and punishes |
| **3** | **Block** | **Only blocks**: guards in place (no walking back) and crouches against lows, so every attack is blocked. It never attacks back | Practising against a blocking opponent: blockstun, chip damage, pushback, frame advantage on block |

**Frame meter** (Training mode, **F1** shows / hides it; `FrameMeter`): two rows of cells, P1 on top and P2 below,
one cell per tick, coloured by what each fighter did: startup (green), active (red), recovery (blue), hitstun
(yellow), blockstun (purple), knockdown (brown), free (grey). It runs while either fighter is busy and then stays on
screen. Next to each row is that player's **frame advantage** after the exchange (+ = could act that many ticks
earlier than the other), e.g. a stab is **-3 on block** and **+2 on hit**.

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
  Input Systems/   PlayerInput.inputactions (Walk, Light Attack, Heavy Attack)
  Resources/Models/  fighter_ppo.onnx, fighter_dqn.onnx (the agents in the game: ppo_v3_3m, dqn_v3_3m) + the v1 agents
  Editor/          NeuralOpponentChecks (Tools > Fighting Game menu)
rl/                RL training and evaluation in Python (see rl/README.md)
MatchLogs/         recorded matches (MatchRecorder)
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
  NeuralOpponent   : a trained PPO / DQN network (Assets/Resources/Models/*.onnx), run by the Inference Engine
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
7. CommitMove    the planned positions are applied (assigned exactly, not through the physics engine)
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

The agents are trained **in Python, without Unity**: the game's rules are ported to Python tick for tick
(`rl/fightsim/`, checked against matches recorded in Unity), wrapped as a gymnasium environment, and trained with
CleanRL's PPO and DQN. Everything (setup, the MDP, training, evaluation, exporting) is in **[rl/README.md](rl/README.md)**.

```powershell
conda activate mlagents
python rl/train.py --algo ppo --total-steps 2000000 --run-name my_ppo --async-envs
python rl/train.py --algo dqn --total-steps 2000000 --run-name my_dqn --device cpu
python rl/tensorboard_launch.py --logdir rl/runs
python rl/export_onnx.py --checkpoint rl/runs/my_ppo/checkpoints/final.pt --name fighter_ppo
python rl/hpsearch.py --algo ppo --trials 10 --name my_ppo_search
```

In short:

- **MDP:** the agent decides every 4 ticks between move (stay / forward / back = block) × crouch × attack (none /
  attack / follow-up), sees 47 numbers about both fighters and the opponent's habits, and is rewarded for damage
  dealt and taken (hits it doesn't block cost 1.5×), +1 / −1 for winning / losing a round, −0.5 for a draw by
  time-out.
- **Opponents:** a curriculum from the idle dummy, through the attack dummy and then the block dummy (one stage
  each), the random-style CPU and the hard CPUs (a punishing CPU and a faster random CPU), to **self-play** against
  earlier copies of itself (70% of rounds: half the newest copy, half a random older one; the rest are the scripted
  opponents). Agents never train against other agents: PPO and DQN only meet in the separate head-to-head evaluation (`rl/head_to_head.py`).
- The 1.5× penalty and the separate dummy stages date from 18 Dec 2026; the agents in the game were trained with
  both. The earlier agents had both dummies in one stage and hits blocked or not costing the same.
- **Settings:** CleanRL's algorithms with settings tuned for this game by a random hyperparameter search
  (`rl/hpsearch.py`: each trial is the first 750k steps of a full run, scored by its mean return against the 8
  scripted opponents).
- **Output:** a log, CSVs, TensorBoard, checkpoints and an evaluation report per run, in `rl/runs/<run-name>/`.
- **Current agents** (`ppo_v3_3m`, `dqn_v3_3m`: 3M steps each with the tuned settings, the six-stage curriculum
  and the 1.5× penalty): each beats its own 2M version head to head (PPO 66%, DQN 80% of 400 matches). PPO wins
  every match against all 8 scripted opponents and blocks about 27% of the attacks that reach it. DQN blocks 75%,
  but long self-play made it more aggressive and it now wins only 45% of matches against the block dummy (the 2M
  version won all of them). Details: [rl/README.md](rl/README.md#current-agents).

### Playing against a trained agent

Play → **Versus** → pick both fighters, then use the button under each side to choose **Player**, **Scripted CPU**,
**PPO agent** or **DQN agent** (only one side can be the Player; with no Player you watch two AIs). The game loads
`Assets/Resources/Models/fighter_ppo.onnx` and `fighter_dqn.onnx`, which `rl/export_onnx.py` writes. To use another
model, drag it into **MatchSetup → PPO Model / DQN Model**. Each match with an agent saves its decisions to
`AgentLogs/` (next to `MatchLogs/`). **Tools > Fighting Game > Check Neural Opponent Models**
checks that Unity's outputs equal PyTorch's.

## Roadmap

1. **Game:** Windows build test, then feature freeze (the pause menu, controls screen and replays are done;
   local 2 players is not planned)
2. **Play tests:** human players against the PPO and DQN agents in the game (the Replays page shows their matches again)
3. **Thesis:** the PPO vs DQN comparison uses the seed-1 agents in the game, `ppo_v3_3m` / `dqn_v3_3m`: the evaluation against
   the fixed scripted opponents (`rl/evaluate.py`), the training curves, play style, and head to head (`rl/head_to_head.py`).
   One seed per algorithm is a stated limitation

## Known limitations

- The per-hit Console messages (`GameLog`) are off by default; set `GameLog.Enabled = true` in `GameLog.cs` to see them while testing.
- **The MatchRecorder writes a file for every match**, including the headless play tests (`NeuralOpponentChecks`), so `MatchLogs/` grows; `rl/tests/parity.py` replays all of them.
- Sprite atlases with **Tight** packing can't be recoloured (SpriteRecolor warns and leaves those frames unchanged).
