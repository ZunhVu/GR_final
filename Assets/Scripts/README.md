# Scripts reference

What every script in this folder does, grouped by role. The project overview is in the [root README](../../README.md).

```
Data (assets)         CharacterData, AttackData, CharacterRoster, ColorPalette
Fighter               BaseFighter → Fighter, FighterAnimator, Health, SpriteRecolor
Control               FighterCommand / IFighterController, PlayerController, TrainingDummy, ScriptedCPU
Match                 MatchSetup, RoundManager, MatchSettings, FrameRateLock
UI / menus            HealthBar, RoundHUD, MatchEndMenu, PauseMenu, MainMenu, ControlsMenu, CharacterSelectMenu
Audio                 SoundManager
RL agent              NeuralOpponent, FighterObservations, OpponentProfile, GameLog
```

---

## Data

### `CharacterData.cs` (ScriptableObject)
One asset per character, made with **Create → Fighting Game → Character**. It holds everything that makes a character different:

| Field | Meaning |
|---|---|
| `displayName`, `portrait` | Shown on the select screen and the health bar |
| `prefab` | What gets spawned. Must have a `Fighter` on its root |
| `maxHealth`, `forwardSpeed`, `backwardSpeed` | Stats |
| `hurtboxOffset`, `hurtboxSize` | Body hurtbox, in sprite units, measured from the feet, facing right |
| `crouchHurtboxOffset`, `crouchHurtboxSize` | Hurtbox while crouching |
| `attacks` | `List<AttackData>` used while standing. Index 0, 1, 2… is what controllers ask for |
| `crouchAttacks` | `List<AttackData>` used while crouching (the same index, e.g. 0 = the low attack) |
| `followUp`, `followUpWindowTicks` | The follow-up attack (target combo) and how many ticks after a hit it can still be started (8). Active Ticks 0 = no follow-up |
| `knockdownFallTicks`, `knockdownDownTicks`, `knockdownGetUpTicks` | How long this character takes to fall, lie down (default, an attack can override it) and get up when knocked down (20 / 20 / 18) |
| `altPalette` | Colours for player 2 in a mirror match |

The code defaults only apply when a new asset is created. The values saved in the asset are what the game uses.

### `AttackData.cs` (`[System.Serializable]` class)
One attack, edited inside the CharacterData's attack list.

| Group | Fields |
|---|---|
| Identity | `name`, `animationState` (Animator state played when it starts) |
| Height | `height`: `AttackHeight.Mid` (blocked standing or crouching) or `AttackHeight.Low` (blocked crouching only) |
| Frame data (ticks) | `startupTicks`, `activeTicks`, `recoveryTicks` |
| Hitbox | `hitboxOffset` (centre), `hitboxSize` |
| Extended hurtbox | `extraHurtboxOffset`, `extraHurtboxSize` (size 0 = none), `extraHurtboxStartTick`, `extraHurtboxEndTick` (0 = until the attack ends) |
| Movement | `forwardMove` (world units the attacker slides toward the opponent; it pushes the opponent's body), `moveStartTick`, `moveEndTick` (0 = until the active ticks end) |
| On the receiver | `damage`, `chipDamage`, `hitStunTicks`, `blockStunTicks` |
| Pushback | `hitPushback`, `blockPushback` (total distance, spread over the stun) |
| Counter / punish | `counterDamageMultiplier`, `counterHitBonusStun`, `punishDamageMultiplier`, `punishCounterBonusStun` |
| Target combo / knockdown | `canFollowUp` (connecting, hit or blocked, opens the follow-up window), `knockdown` (a clean hit knocks the receiver down), `knockdownDownTicks` (how long this attack keeps the receiver lying down; 0 = the receiver's default) |

`isValid` is true when `activeTicks > 0`. `hasExtraHurtbox` is true when the extended hurtbox has a size.

### `CharacterRoster.cs` (ScriptableObject)
`List<CharacterData> characters`: the selectable characters, in button order.

### `ColorPalette.cs` (ScriptableObject)
Colour-swap rules for `SpriteRecolor`, made with **Create → Fighting Game → Color Palette**. A new palette starts with the Myrmillo gold rules (`Reset()`).

- **Materials**: colours that count as one kind of stuff. Touching pixels of the same material form a body part.
- **Swaps**: `from` → `to` with a `where` (Everywhere, TopPart, MiddlePart, BottomPart, NextToColor + `with`). They're checked in order, and the first match wins.
- `tolerance` (± per channel, 0–255), and `topLimit` / `bottomLimit` / `bottomReach` (part position, as a fraction of the sprite height from the top).
- `Close(a, b)`: colour comparison within tolerance.

---

## Fighter

### `BaseFighter.cs` (abstract): shared rules
What happens **to** a fighter. Every fighter type inherits these rules.

| Member | Purpose |
|---|---|
| `SetOpponent`, `SetStage` | Set by MatchSetup |
| `Hurtbox`, `IsHitBy(Rect)` | The body box in world space. A hit = rectangle overlap |
| `LocalBoxToWorld(offset, size)` | Converts a sprite-space box to world space (follows position, scale and facing) |
| `IsHitstun`, `IsBlockstun`, `IsStunned`, `StunTicksLeft` | Stun state (`StunTicksLeft` includes knockdown) |
| `IsKnockedDown`, `KnockdownTicksLeft`, `KnockdownTotalTicks`, `CurrentKnockdownPhase` (None / Fall / Down / GetUp) | Knockdown: started by a clean hit from an attack with `knockdown`. Replaces the hitstun. The fighter can't act and can't be hit (`IsHitBy` is false, `ReceiveHit` returns None) until it has got up |
| `CanAct` | Not stunned and not knocked down |
| `OnHitLanded(type, atk)` | Called on the attacker by `ReceiveHit` after its attack reached the opponent (Fighter opens the follow-up window here) |
| `ReadCommand`, `Advance`, `CollectHits`, `Move` | Tick phases, empty here and filled in by `Fighter` |
| `Position`, `PlaceAt(p)` | The fighter's exact position, used by all gameplay (hitboxes, distances, walls, pushback, the AIs, the agents' observations, the match log). `PlaceAt` sets it, the Transform and (in Fighter) the Rigidbody2D, which only follows it for display: a position read back from the physics engine can be a float32 step off (its centre of mass is offset from the fighter's centre), enough to change a hit at exactly maximum reach. Kept exact since 18 Dec 2026, so the game matches the Python simulator bit for bit |
| `PlannedX`, `LastX`, `ShiftPlanned`, `CommitMove`, `BodyHalfWidth` | Body collision: `Move` only plans the new x, RoundManager pushes overlapping bodies apart with `ShiftPlanned` (never through a wall), `CommitMove` applies it. `BodyHalfWidth` = the box collider's size × scale / 2 (not its physics bounds, which are recomputed from the body's position) |
| `ReceiveHit(atk, attackerX, attacker)` | Block / normal / counter / punish counter, damage, stun, pushback. Fires `HitReceived` |
| `TickStun()` | Counts stun and knockdown down. The hit tick itself doesn't count |
| `ApplyPushback`, `IsAgainstWall`, `ConsumePush`, `ClampToStage` | Pushback (sent to the attacker if the defender is cornered) and wall limits |
| `SetFacing`, `UpdateFacing`, `IsHoldingBack` | Facing and "holding back = block" |
| `FixedUpdate` | Fallback that steps the fighter alone when no RoundManager drives it |
| Abstract / virtual | `OnResetFighter`, `WantsToBlock`, `AllowBlock`, `OnInterrupted`, `CurrentAttackPhase`, `RecoveryTicksLeft`, `LastCommand` (the command used this tick, read by MatchRecorder) |
| ⋮ menu **Debug: Receive Hit** | Hits this fighter with `debugHit` in Play mode |

### `Fighter.cs`: the standard fighter
What a fighter **does**, using its `CharacterData`.

| Member | Purpose |
|---|---|
| `Setup(data)` | Copies speeds, hurtbox and max health from the data |
| `SetStart(pos, faceRight)` | Spawn position and facing, also used for round resets |
| `SetController`, `FindController` | Who controls it. The first enabled `IFighterController` is used if none is set |
| `GetAttack(i)`, `AttackHitbox(atk)`, `AttackWouldReach(i)` | Attack lookup, hitbox rectangle, "would it hit right now?" |
| `ReadCommand` | Gets this tick's `FighterCommand` |
| `Advance` | Ends a finished attack, starts the follow-up if `cmd.followUp` and it is available (cancelling the attack that hit), otherwise starts a requested attack if idle and free, steps the attack tick |
| `HasFollowUp`, `FollowUpAvailable`, `FollowUpTicksLeft`, `FollowUpAfterBlock`, `IsFollowUp`, `FollowUpIndex` (-2) | Target combo: for `followUpWindowTicks` after a `canFollowUp` attack connects (hit or blocked, not a whiff). Closed by starting any attack or being hit |
| `CollectHits` | Records a hit (once per swing) when the active hitbox overlaps the opponent |
| `Move` | Stun / knockdown countdown, facing, walking (locked while attacking, stunned or knocked down), the attack's forward slide (`AttackStep`), pushback, wall clamp. Sets `PlannedX`; `CommitMove` then assigns it with `PlaceAt` (not `rb.MovePosition`, see `Position`) |
| `CurrentAttackPhase`, `HitboxActive`, `RecoveryTicksLeft` | Attack timing information |
| `ExtraHurtboxActive`, `ExtraHurtbox`, `IsHitBy` | Extended sword-arm hurtbox |
| `AttackSerial` | Goes up by one each time an attack starts (used by the animator and the input buffer) |
| `OnAttackStarted`, `OnAttackTick` | Empty hooks for characters with unique mechanics (index `FollowUpIndex` for the follow-up) |
| `OnDrawGizmos` | Green hurtbox, light-green extended hurtbox, yellow / red hitbox |

### `FighterAnimator.cs`
Drives the Animator from the fighter's state (`MoveDir`, `IsHitstun`, `IsBlockstun`, `IsAttacking`).
It plays the attack's `animationState` whenever `AttackSerial` changes, plays `hit` / `block` on `HitReceived`,
and draws the attacker above the opponent (`attackSortingOrder`).
When knocked down it plays `knockdown`, then `down`, then `getup`, each when its phase starts (placeholders until those states exist: `hit`, then `crouch_hit` / `crouching`), and `idle` after.
These states need no transitions: the script plays them. Loop off for `knockdown` and `getup`, on for `down`.
A missing attack state logs one warning instead of failing.

### `Health.cs`
`Current`, `Max`, `IsKO`, `TakeDamage`, `ResetHealth`, `SetMax` (called by `Fighter.Setup`).

### `SpriteRecolor.cs`
Palette swap at runtime. It makes a recoloured copy of every animation frame and shows it instead of the original.

| Member | Purpose |
|---|---|
| `SetPalette(palette)` | MatchSetup gives P2 the alt palette in a mirror match. `null` = off |
| `Prewarm()` | Recolours every frame of every clip up front, so nothing slow happens mid-fight |
| `LateUpdate()` | Swaps the sprite the Animator picked for its copy |
| `MakeSprite(s)` | Cuts the frame out of its texture (handles atlas packing and trimming), recolours it, and makes a sprite with the same pivot |
| `Recolor(px, w, h)` | Labels materials, flood-fills body parts, then applies the first matching rule per pixel |
| `Matches`, `TouchesColor`, `MaterialOf` | Rule checks |
| `ReadPixels(texture)` | Reads pixels directly, or copies them back from the GPU (slow) if Read/Write is off |
| `ClearCache()` | Destroys the copies (never the originals) |

Tight-packed atlas sprites can't be recoloured. It logs a warning and leaves them as they are.

---

## Control

### `FighterCommand.cs`
```csharp
public struct FighterCommand { public float moveX; public int attack; public bool crouch; public bool guard; public bool followUp; }   // attack -1 = none
public interface IFighterController { FighterCommand GetCommand(BaseFighter self); }
```
Every controller implements `GetCommand`, which `Fighter.ReadCommand` calls once per tick.
Controllers only ask. `Fighter` decides what is allowed.
`guard` blocks in place without holding back. Only the training dummy uses it; players block by holding back.
`followUp` starts the follow-up when it is available and is ignored otherwise (so a controller can send it freely; the RL agent masks it instead).

### `PlayerController.cs`
Keyboard / gamepad input through the Input Actions asset (`Walk`, `Light Attack`; `Heavy Attack` on K is not used yet). `MatchSetup` adds it and calls `Init(actions)`.

- **Walk** is polled every tick (`ReadValue<Vector2>().x`).
- **Light Attack** is an event (`performed`) that sets a flag. The flag starts a **buffer** of `bufferTicks` (6).
  The buffer is cleared when the fighter's `AttackSerial` changes (one press = one attack).
- A buffered press sends `attack = 0`, plus `followUp` if **forward** (toward the way the fighter faces, not crouching) was
  held at the press. So after a Stab / Low Stab connects, **forward + attack** gives the follow-up and attack alone another
  normal attack on the first free tick, the same choice the RL agents and the scripted CPU have. Outside the follow-up
  window `followUp` is ignored, so forward + attack is just the normal attack.

### `TrainingDummy.cs`
Practice opponent, set up with `Init(opponent, startState)`. Number keys **1 / 2 / 3** switch the state during the fight,
and `OnGUI` shows the current state in the top-left corner.

| State | Behaviour |
|---|---|
| Idle | nothing |
| Attack | requests a random standing attack every tick (it comes out as soon as the fighter is free), and always the follow-up when a hit or block allows it |
| Block | **Only blocks**, for practising against a blocking opponent: sends `guard` (blocks in place, no walking back) and crouches when the opponent's current attack is a low, so every attack is blocked. It never attacks back. (The RL training's block dummy in `rl/fightsim/controllers.py` is different: it counter-attacks after blocking, to teach the agents that a blocked follow-up is unsafe) |

### `ScriptedCPU.cs`
Rule-based AI and the RL baseline, set up with `Init(opponent)`. `Decide` runs every `reactionTicks`:
block (chance, crouching against lows) if `IsThreatened` → attack (chance) if one reaches → back off / wait → otherwise walk in.

- `PickReachableAttack` looks through the **standing and crouching** attack lists together (each attack once, from a
  random start) using `AttackWouldReach`. A crouching attack is done by sending `crouch = true` and the attack on the
  same tick, so the fighter crouches and takes the crouching list.
- **Going low:** the CPU remembers for `rememberBlockTicks` (60) that the opponent blocked standing. Then, with
  `lowVsStandingBlockChance` (70%), it tries the crouching attacks first, because a low gets past a standing block.
- **Follow-up:** checked every tick. When `FollowUpAvailable`, it decides once and presses after `followUpDelayTicks` (2): `followUpChance` (80%) after a hit, where it combos, but only `followUpOnBlockChance` (15%) after a block (`FollowUpAfterBlock`), where it can be punished.
- A knocked-down opponent can't be hit, so `AttackWouldReach` is false and the CPU just walks in while it gets up.
- `Roll(chance)` makes a weighted random yes/no.
- All randomness comes from one `System.Random`. With `randomSeed` on (the default) its seed comes from the clock
  (`RandomSeed.FromClock`), new every match and different for P1 and P2, so the CPU never plays a match the same
  way twice. Off, it always uses `seed`, so a test can be repeated. The seed used (`Seed`) is saved in the match log.

---

## Match

### `MatchSetup.cs` (FightingScene)
Builds the match in `Awake`:
1. Picks the mode and characters (`MatchSettings`, or `defaultMode` / `defaultP1` / `defaultP2`).
2. Spawns both prefabs (`Setup`, `SetStage`, `SetStart`).
3. Links the opponents.
4. Controllers (`AssignController`): Training = `PlayerController` (P1) against the `TrainingDummy` (starting in `dummyStartState`).
   Versus = each side follows `MatchSettings.p1Controller` / `p2Controller` (`defaultP1Controller` / `defaultP2Controller` without
   the select screen): `PlayerController`, `ScriptedCPU`, or a `NeuralOpponent` running the PPO / DQN network (`ppoModel` / `dqnModel`,
   or `Resources/Models/fighter_ppo` / `fighter_dqn` when empty). Only one side can be the Player (two Players → P2 becomes the CPU);
   a missing model logs an error and uses the scripted CPU. The unused controllers are disabled (`DisableControllers`).
5. Gives P2 the alt palette in a mirror match.
6. Sets up the health bars, calls `RoundManager.SetTrainingMode` (Training or not), then `RoundManager.SetFighters`.

**Escape** loads `menuScene` (CharacterSelect), but only in a scene without a `PauseMenu`; with one, Escape belongs to the pause menu. Helpers: `GetOrAdd<T>`, `SetEnabled<T>`.

### `RoundManager.cs`
The referee and the clock. `fighters[0]` is P1 and `fighters[1]` is P2.

| Member | Purpose |
|---|---|
| `roundTimeSeconds` (100), `roundsToWin` (2) | The rules: 100 s rounds, first to 2 rounds wins the match |
| `introDelay`, `roundOverDelay`, `matchOverDelay` | Pauses in seconds. During them the fighters' input is locked (`InputLocked`). Set `introDelay` to 0 for training |
| `Phase` | `Intro` (ROUND n / FIGHT!) → `Fighting` → `RoundOver` (K.O. / TIME) → next round, or `MatchOver` (P1 WINS) → Retry / Quit menu |
| `autoRestartMatch` | Off: after `matchOverDelay` the match waits (`WaitingForRetry`) for MatchEndMenu. On: a new match starts by itself (for training) |
| `MatchWinnerIndex` | 0 = P1, 1 = P2, -1 = draw, -2 = match not over |
| `StepFighters()` | One tick, phase by phase for all fighters: ReadCommand → Advance → CollectHits → apply hits → Move → `SeparateBodies` → CommitMove. Hits are only applied while `Fighting` |
| `SeparateBodies(a, b)` | Body collision. Sides come from the positions before the tick (so nobody walks through). The overlap is shared by how far each moved toward the other: the faster one pushes the slower. A fighter stopped by a wall makes the other give back the rest. Body width = the fighter's Collider2D |
| Round end | KO → the other fighter wins; both KO on the same tick → draw. Time out → more health (as a fraction of max) wins, equal → draw. **A draw gives both a round**, so a match always ends |
| `StartMatch()`, `StartRound()` | Reset the score / reset the fighters and the clock (`StartRound` is what the RL training loop will call). `ResetRound()` = `StartRound()` |
| `TimerTicksLeft`, `TimeLeftSeconds`, `Wins(i)`, `RoundNumber`, `CurrentPhase`, `Announcement`, `LastRoundWinner` | Read by `RoundHUD` (and later the agent) |
| `RoundEnded`, `MatchEnded` (events) | Fire with the winner: 0 = P1, 1 = P2, -1 = draw |
| `MatchStarted`, `RoundStarted`, `CommandsRead`, `HitApplied`, `TickFinished`, `ManualRestart` (events) | For watchers such as `MatchRecorder`: they only read the game. `CommandsRead` fires every tick after all commands are read; `HitApplied` gives the hit, its result and the damage |
| `MatchTick` | Ticks since the match started. Match logs stamp inputs and events with it |
| `LastRoundReason`, `IntroTicks`, `RoundOverTicks`, `MatchOverTicks`, `GetFighter(i)`, `FighterCount` | Read by the recorder |
| `Drives(f)` (static) | True if this manager steps fighter `f`, so the fighter skips its own fallback |
| `maxTicksPerFrame` | Caps catch-up after a hitch via `Time.maximumDeltaTime` (slow down instead of jumping) |
| `logFrameAdvantage` | Logs who acts first after each hit or block |
| `trainingMode`, `SetTrainingMode`, `IsTrainingMode`, `refillDelayTicks` | Training: no intro, no timer, no KO or rounds; `RefillHealth` refills a fighter after `refillDelayTicks` (60) free ticks, or right away after a KO |
| **R** / **Shift + R** | Restart the round / restart the match (off when `AllowManualRestart` is false, e.g. during a replay) |
| `ApplyRules(...)`, `RestartRound()`, `BeforeTick` (event), `Halted`, `AllowManualRestart` | For replays: the logged rules, an R restart on the logged tick (`BeforeTick` fires at the start of every tick), and stopping the fight at the end of an unfinished log |

The timer counts **ticks** (6000 for 100 s), not real time, so it's exact and the same on every run.

**Several arenas:** each fighter stores the RoundManager that steps it (`BaseFighter.Driver`, set in `StartMatch`), so
`Drives(f)` works per arena and many RoundManagers can run in one scene.

### `MatchRecorder.cs`
Writes a JSON log per match (put it on the RoundManager's GameObject): setup, input changes, events and stats.

| Member | Purpose |
|---|---|
| `record`, `recordTraining`, `saveUnfinished`, `logAttackStarts`, `folderName` | Options. Training mode isn't logged unless `recordTraining`. Turn `record` off for RL training |
| `OnMatchStarted` | New log: rules, players (character, controller, `DataHash`, the CPU's / agent's `seed`), and saves an unfinished previous match (Shift + R) |
| `OnCommandsRead` | Every tick: each fighter's `LastCommand`, written only when it changes (`Pack` compares them) |
| `OnHitApplied`, `OnTickFinished` | Stats and events: hits, blocks, damage, knockdowns; attacks started (via `AttackSerial`) |
| `OnRoundEnded`, `OnMatchEnded` | Round results (health, exact positions after that tick's move), then the summary and `Save()` |
| `OnManualRestart` | R / Shift + R become events, so a replay restarts at the same tick |
| `OnDestroy` | Leaving the scene saves an unfinished match (`endedBy` = quit) |
| `DataHash(data)` | Fingerprint of a character's gameplay numbers: shows if a log was recorded with different data (public: the replay page uses it) |
| `LogFolder()` | Where the logs are: `<project>/MatchLogs` in the Editor, `persistentDataPath/MatchLogs` in a build |

Nothing is recorded while a replay is watched (`ReplaySession.IsActive`).

`moveX` is stored as -1 / 0 / +1. The fighter only uses its sign past ±0.1, so this replays exactly.

`FormatVersion` 2 (since 18 Dec 2026): a round's `x` is the exact `Position` after that tick's move. Format 1 stored
the Transform, which the physics engine hadn't moved yet on that tick, so the position before the move.

### Replays: `ReplaySession.cs` (static), `ReplayController`, `ReplayPlayer.cs`, `ReplayMenu.cs`, `ReplayRow.cs`
A saved match is played again from its log: the same characters, start positions and rules, and every recorded input
fed back on its tick. The game is deterministic, so the same match plays out (the Python parity test checks this too).

| Script | Where | What it does |
|---|---|---|
| `ReplaySession` (static) | — | The picked log and characters, carried into the fight scene like `MatchSettings`. `Load(path)`, `FindCharacter(roster, name)`, `SameNumbers` (`dataHash` check), `ControllerName`, `ResultText`. `ReturnToReplays` makes the main menu open the Replays page again |
| `ReplayController` | in `ReplaySession.cs` (plain class, `IFighterController`) | One side of the replay: returns the logged command for `RoundManager.MatchTick` (the last change stays until the next one) |
| `MatchSetup` | FightingScene | `BuildReplay()` when `ReplaySession.IsActive`: spawns the characters at the logged `startX` / facing, gives both a `ReplayController`, applies the logged rules (`RoundManager.ApplyRules`) and turns R off |
| `ReplayPlayer` | FightingScene, on the Canvas | Shows `replayLabel` / `infoText`; restarts rounds on the logged R ticks (`RoundManager.BeforeTick`); compares every round end with the log (winner, health); at the end (winner shown, or the end of an unfinished log: `RoundManager.Halted`) shows `endPanel` with `watchAgainButton` (reloads the scene) and `backButton` / Escape (main menu → Replays page), and `checkText` says whether the replay matched |
| `ReplayMenu` | Menu scene, on the Replays page | Reads `MatchLogs/*.json` when the page opens, newest first, one copy of `rowTemplate` per match under `listContent` (a Scroll View's Content with a Vertical Layout Group + Content Size Fitter). **Watch** starts the replay, **Delete** / `deleteAllButton` remove logs (asked first on `confirmPanel` with `confirmYesButton` / `confirmNoButton`, if set). Keeps the keyboard-selected row in view. In the Editor deleted logs go to `MatchLogs/deleted/` (`keepDeletedInEditor`) |
| `ReplayRow` | on the row template | `dateText`, `charactersText`, `controllersText`, optional `resultText` (result, "(older version)" when the `dataHash` differs, "Character missing"), `watchButton`, `deleteButton` |

During a replay the pause menu works as usual (Escape: Continue). Its Character Select button is hidden but keeps its
place (so the buttons don't move), and Main Menu is relabelled `replayExitLabel` ("Exit") and returns to the Replays page; the Retry / Quit menu (`MatchEndMenu`) isn't used.

### `ControlsMenu.cs` and `KeyBindings.cs` (static)
The controls layout on the main menu's controls page: **Right**, **Left**, **Crouch** and **Light Attack**, each in a
key box: an Image with a **Button** component and a TMP text child that shows the key (keys are caught, never typed).

- The boxes are locked until **Change Layout**. Then clicking a box (or Enter on it) waits for a key (`InputSystem.onAnyButtonPress`,
  keyboard only); Escape cancels that key. **Save** applies and saves the keys, the page's **Back** button (or Escape) throws the changes away and stays on the page (`CancelEditing`; when not changing, Back returns to the main menu),
  **Reset** fills in the defaults (kept only on Save). Leaving the page without Save throws the changes away.
- Picking a key another action already has **swaps** them: the other action gets this one's old key, or no key if
  this one had none (shown as "-"). **Save** is refused while an action has no key. Escape (pause) and R (restart
  round) can't be used.
- `noteText` is filled in with the moves that have no key of their own: block = back, crouch block = crouch + back,
  low attack = crouch + attack, follow-up = forward + attack (with the current keys).
- `BlocksEscape` stops the main menu's Escape (Back) while a key is being caught. Put the script on the controls page (or under it).

`KeyBindings` stores the player's keys as binding overrides on the PlayerInput asset (the defaults stay in the asset),
saved as JSON in PlayerPrefs. `PlayerController.Init` calls `KeyBindings.LoadSaved`, so every fight uses them.
Fields: `actions` (the PlayerInput asset), the four key boxes (`rightBox`, `leftBox`, `crouchBox`, `lightAttackBox`), `changeLayoutButton`, `saveButton`, and optional
`resetButton`, `noteText`, `statusText`. There is no separate Cancel field: MainMenu's Back asks `IsEditing` first.

### `PauseMenu.cs`
The pause menu of the fight scene. **Escape** (or **Start** on a gamepad) opens and closes it; not while the
Retry / Quit menu is up. Open, it sets `Time.timeScale = 0`, which stops `FixedUpdate`: the timer, the fighters, the AI
and the match log all stop on the same tick and go on from exactly there. The music plays at 30% and the fight sounds
pause (`SoundManager.SetPaused`). R (restart) and attack presses are ignored while paused.

| Field | Use |
|---|---|
| `panel` | The object holding the buttons and sliders. Put the script on the **Canvas**, not on this panel, and untick the panel |
| `continueButton` | Closes the menu, the fight goes on |
| `characterSelectButton` | Back to character select (the picks are cleared; mode and controllers stay) |
| `mainMenuButton` | Back to the main menu |
| `musicSlider`, `effectsSlider` | Volume 0 to 1 (`SoundManager.MusicLevel` / `EffectsLevel`, saved in PlayerPrefs; the main menu's options page sets the same values) |

Every field is optional. Leaving the scene always sets the time scale back to 1.

### `MatchEndMenu.cs`
Shows `panel` (with `retryButton` and `quitButton`) when `RoundManager.WaitingForRetry`, and selects Retry so the keyboard works.
**Retry** = `RoundManager.StartMatch()` (same fighters, 0 - 0). **Quit** loads `quitScene` (Menu). Not shown during a replay (`ReplayPlayer` has its own end menu).
Put the script on the Canvas, **not** on the panel: a hidden object stops running its scripts.

### `FrameMeter.cs`
Training mode's frame meter, on FightingCanvas. Every tick (`RoundManager.BeforeTick` / `TickFinished`) it stores a
cell per fighter: the attack phase (`CurrentAttackPhase`), else hitstun / blockstun / knockdown, else free. An exchange
starts when either fighter is busy and ends (the meter freezes) when both are free; `R` / a new round clears it.

**Frame advantage** comes from when each fighter can act again (`CanAct` and `RecoveryTicksLeft == 0` at the start of a
tick): once both can and both were busy, a player's advantage = the tick the other could act again − the tick it could.
An attack started on the first free tick still counts from that tick, so blockstrings work; after each number both
must be busy again for the next. A whiff (only one side busy) shows none. Checked against the engine (the Python copy):
stab −3 on block, +2 on hit, as in `rl/tests/run_tests.py`.

| Field | Use |
|---|---|
| `meterImage` | A RawImage: the script draws the cells into a small point-filtered texture on it. You place and size it (right-click the component → *Match RawImage size to the cells (x2)*: 642 × 40, pixel-exact; the default 100 × 100 would squash it) |
| `p1AdvantageText`, `p2AdvantageText` | TMP texts for each player's advantage ("+2" green, "-3" red, "0" white) |
| `p1InfoText`, `p2InfoText`, `infoFormat` | Optional: each player's last attack's frame data from its `AttackData`, no move name: `infoFormat` ("startup: {0}  active: {1}  recovery: {2}") gets the startup, active and recovery ticks. P1's text only shows P1's attacks, P2's only P2's |
| `showInTraining` / `showInVersus`, `toggleKey` (F1) | When it shows |
| `maxCells` (80), `cellWidth` (3), `cellHeight` (8), `gap`, `rowGap`, colours | Look. A longer exchange scrolls |

Put the script on the Canvas, not on the RawImage (hiding the meter would stop it).

### `RoundHUD.cs`
Shows the RoundManager's state. All fields are optional.
`timerText` (turns `timerLowColor` at `lowTimeSeconds` and below), `p1RoundMarkers` / `p2RoundMarkers`
(one Image per round needed to win, gold when won), `announcementText` (the big centre text, hidden when empty). In Training mode the timer and markers are hidden.

### `MatchSettings.cs` (static)
`mode` (`GameMode.Training` / `Versus`), `p1`, `p2`, `p1Controller` / `p2Controller` (`ControllerType.Player` / `ScriptedCPU` / `PPO` /
`DQN`, kept between matches), `HasPicks`, `ClearPicks()`, `Describe(type)`, `Next(current, otherSide)` (the next choice, skipping
Player when the other side is the Player). Carries the menu's mode and the select-screen picks into the
fight scene, because static values survive scene loads.

### `FrameRateLock.cs` (static)
Runs automatically before the first scene loads (`RuntimeInitializeOnLoadMethod`). It turns VSync off,
sets `targetFrameRate = 60`, and keeps `fixedDeltaTime = 1/60`.

---

## RL agent

### `FighterObservations.cs` (static)
The agent's 47 observations, in one place: `Collect(list, self, opponent, roundManager, profile, followUpAllowed, observeProfile)`.
Used by `NeuralOpponent`. `rl/fightenv/env.py` builds the same numbers in Python, so a network trained
there sees the same inputs in the game.

### `NeuralOpponent.cs` (`IFighterController`)
A trained PPO or DQN network (trained in Python, `rl/`, with CleanRL) playing a fighter, on either side. It runs on the CPU with the Inference
Engine (`com.unity.ai.inference`), with no ML-Agents trainer or Academy. `Init(me, opponent, roundManager, model, algorithm)` sets it up.
It reproduces the training environment: a decision every `decisionPeriod` (4) ticks, held in between, with an attack press
held until it comes out. Observations come from `FighterObservations`, including its own `OpponentProfile` (reset each round).
- **PPO:** one choice per branch from the 8 actor logits, with the follow-up masked when unavailable. The choice is sampled
  (`samplePolicy`, as in training and evaluation) or the most likely one. The sampling seed comes from the clock
  every match (`randomSeed`, on by default; off: `seed` + side) and is saved in the match log. DQN uses no randomness.
- **DQN:** the joint action with the highest of the 18 Q values; an unavailable follow-up is played as "no attack".

Models: `Assets/Resources/Models/fighter_ppo.onnx` and `fighter_dqn.onnx` (the 3M agents, `rl/runs/ppo_v3_3m` and `dqn_v3_3m`, final checkpoints, since 18 Dec; before them the tuned agents `ppo_v2_tuned` / `dqn_v2_tuned`; the PPO network has two
hidden layers of 512, the DQN one 120 and 84), written by
`rl/export_onnx.py` (input `obs` [1, 47]; output `logits` [1, 8] or `q_values` [1, 18]). The earlier v1 agents
(`fighter_ppo_v1.onnx` / `fighter_dqn_v1.onnx`) were removed on 20 Dec 2026 and remain in git history. `Run(obs)` / `RunOnce(asset, obs)` run one forward pass, used by the checks.

**Decision report** (`AgentDecisionReport.cs`): when a match ends, each neural opponent prints to the Console the
softmax probabilities of its decisions, averaged over the match and split by situation (out of reach, in reach,
opponent attacking, opponent vulnerable, my follow-up ready), plus how often each option was actually chosen and how
confident it was (the average probability of its top choice). Every decision (round, tick, situation, probabilities,
chosen action, raw logits or Q values) is saved to `AgentLogs/<time>_<side>_<algo>_<model>.csv` in the project folder.
- **PPO:** the softmax of each branch's logits, the distribution it samples from.
- **DQN:** it doesn't sample (it plays the highest Q value), and its 18 Q values are often within ~0.01 of each other, so
  the report shows `softmax(Q / dqnSoftmaxTemperature)` (0.01) summed per branch, and the mean gap between its best
  and second-best Q.
- Inspector: `printDecisionReport`, `saveDecisionLog`, `dqnSoftmaxTemperature`, `decisionLogFolder`.

**Checks** (`Assets/Editor/NeuralOpponentChecks.cs`, menu **Tools > Fighting Game**):
- *Check Neural Opponent Models*: the Inference Engine's outputs equal PyTorch's for observations from real games (`rl/exports/*.vectors.json`).
- *Play Test Neural Opponents*: the two controller buttons cycle correctly (never two Players); 8 fast-forwarded matches with
  different controllers per side (Player standing still, scripted CPU, PPO, DQN; AI on the left; AI vs AI). Results go to
  `Logs/neural_opponent_playtest.json`.
- Headless: `Unity.exe -batchmode -projectPath . -executeMethod NeuralOpponentChecks.RunAllBatch -logFile Logs/neural_check.log`.

### `OpponentProfile.cs`
The opponent's habits, measured during play (the agent's short-term memory). 7 rates from 0 to 1, each a moving
average (weight 0.15) over the recent times the situation came up, starting at 0.5:
`BlockRate` (blocked when free and attacked), `CrouchBlockShare`, `AttackRate` (attacked within 8 ticks when free and
in range), `LowShare`, `FollowUpAfterBlock`, `AttackAfterBlockstun` (within 10 ticks), `WhiffRate`.
`Tick` runs every tick from `NeuralOpponent.GetCommand`; `OnWeHitThem` / `OnTheyHitUs` come from the fighters' `HitReceived`.
`Write(list, enabled)` appends the 7 rates to the observations.
Reset each round (`resetProfileEachRound`) or each match.

### `GameLog.cs` (static)
`GameLog.Info(message)` replaces `Debug.Log` for the per-hit messages. They are off by default (`GameLog.Enabled = false`,
since 20 Dec 2026); set `Enabled = true` in `GameLog.cs` to see every hit, block and round result in the Console.

---

## Audio

### `SoundManager.cs`
All music and sound effects. It creates itself when the game starts (nothing to add to a scene) and stays across scenes.
The files are in `Assets/Resources/Sounds`; the file for each sound and the volumes are at the top of the script.

| When | Sound |
|---|---|
| Menu / CharacterSelect / FightingScene | `menu_soundtrack` / `character_select_soundtrack` / `battle_soundtrack` (loop) |
| Menu buttons | `new_button`; picking a character `new_character_pick` |
| Start on the character select (both picked) | `new_select_finish` (keeps playing into the fight) |
| A round's countdown starts (not Training) | `new_starting_horn` |
| The follow-up is pressed (starts) | `new_shield_bash` (other attacks have no sound when pressed) |
| An attack is blocked / hits | `final_block` / `new_hit`: each restarts from the beginning, cutting off the previous one |
| A hit knocks a fighter down | `new_knockdown` |
| The match ends | `new_tuba` + `win_crowd` (low, in the background; stops on Retry or leaving the arena) |

It only reads the `RoundManager` events and the fighters, so the fight and the RL agents are not affected.
`MusicLevel` / `EffectsLevel` (0 to 1, saved in PlayerPrefs) scale the volumes; `SetPaused(true)` plays the music at
30% and pauses the fight sounds. Menu sounds use their own source, so buttons still click while paused.

---

## UI / menus

### `HealthBar.cs`
Shows a `Health` as a Filled image, with a lighter damage trail that waits `trailDelay` and then slides down
over `slideDuration`. `SetTarget(health, portrait)` is called by MatchSetup. Set **Fill Origin = Right**
to mirror the bar for player 2.

### `MainMenu.cs` (Menu scene)
**Play** opens the mode page (`modePage`, hiding `mainPage`); **Back** or Escape returns. **Versus** / **Training** set `MatchSettings.mode`, clear the picks and load CharacterSelect. **Options** opens the options page (`optionsPage`): `musicSlider` / `effectsSlider` set the same saved volumes as the pause menu (`SoundManager.BindVolumeSlider`), `optionsBackButton` or Escape returns. **Controls** opens the controls page (`controlsPage`, holding the `ControlsMenu` key layout); `controlsBackButton` or Escape returns (not while a key is being caught). **Replays** (`replaysButton`, on the mode page) opens the replays page (`replaysPage`, holding `ReplayMenu`; it re-reads the logs each time it opens); `replaysBackButton` or Escape returns to the mode page (while a "Delete?" question is up, they answer No). Coming back from a replay opens this page again. The options, controls and replays fields are optional. **Exit** quits (it stops Play mode in the Editor).

### `CharacterSelectMenu.cs` (CharacterSelect scene)
- Builds one button per roster character (it fills a child Image named **Portrait**).
- Flow: P1 pick → opponent pick (CPU in Versus, dummy in Training) → **Start**, which writes the picks to `MatchSettings` and loads FightingScene. The instruction text shows the mode.
- **Versus: one controller button per side** ("P1: Player", "P2: Scripted CPU"...), under that side's preview. Each click picks the
  next of Player / Scripted CPU / PPO agent / DQN agent (`MatchSettings.p1Controller` / `p2Controller`); Player is skipped while the
  other side is the Player. With no Player, the two AIs play each other. Drag buttons into `p1ControllerButton` / `p2ControllerButton`,
  or leave them empty: copies of Start are made. Hidden in Training.
- **Back** undoes the last pick, or returns to the Menu when nothing is picked.
- `Refresh()` updates the text, previews and faded / usable buttons (`SetUsable`, using a CanvasGroup).

---

## Conventions

- **Ticks, not seconds:** all gameplay timing is in ticks of 1/60 s.
- **Boxes** are written in sprite units, facing right, measured from the feet (the pivot). `LocalBoxToWorld` handles position, scale and facing.
- **Controllers never change the game directly.** They only return a `FighterCommand`.
- **Names that code looks up:** the input actions `Walk` / `Attack`, the button child `Portrait`, Animator states
  (`hit`, `block`, each attack's `animationState`), and the scene names in the build list.
