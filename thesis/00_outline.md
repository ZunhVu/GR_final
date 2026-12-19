# Thesis outline

**Title (working):** Building a Fighting Game with a Reinforcement Learning CPU
**Template:** SOICT Game Thesis Template (English), with the experiments placed in Chapters 5 and 6
**Type:** research + application (a playable game and a study comparing PPO and DQN)

Each chapter opens with why it exists and what it covers, and closes with what it found and a lead-in to the next
chapter (see the writing guide). Figures and tables listed below are the planned ones.

---

## Front matter

- **Title page**: title, name, email, program, supervisor, department, school, date
- **Acknowledgments** (100–150 words)
- **Abstract** (200–350 words, paragraphs only): draft in `01_abstract.md`
- **Table of contents, list of figures, list of tables**
- **List of abbreviations**: RL, MDP, PPO, DQN, GAE, CPU, AI, ONNX, FPS, HUD, KO, EMA, CI, UI

---

## Chapter 1. Introduction

**Opening:** why fighting game opponents are worth studying.

### 1.1 Motivation
Fighting games are a large genre (one-on-one, frame-precise, real-time decisions). Single-player play depends on the
CPU opponent, which is usually scripted: hand-written rules, difficulty set by reaction time or randomness. Scripted
CPUs are predictable, exploitable and costly to tune by hand. RL can learn behaviour from play instead.

### 1.2 Objectives
1. Build a complete, playable 2D fighting game in Unity with frame data, blocking, counter hits, a target combo and
   knockdowns.
2. Train CPU opponents with RL that players can fight inside the game.
3. Compare two RL algorithms, PPO (policy gradient) and DQN (value based), on the same game and setup.

### 1.3 Scope and target audiences
In scope: one character (Myrmillo) in mirror matches, keyboard / gamepad, Windows, Versus and Training modes, offline
training, agents fixed at play time. Out of scope: online play, several characters, local two-player, learning
during a match. Audiences: players who want a sparring partner, small game teams who want a trained CPU, students
studying RL in games.

### 1.4 Proposal
A deterministic tick engine in Unity; a Python copy of the game logic checked tick for tick against Unity's match
logs; a Gymnasium environment; PPO and DQN trained with a curriculum and self-play; ONNX export and in-game inference.

### 1.5 Thesis organization
One paragraph per chapter.

**Closing:** the problem and the plan; Chapter 2 surveys what exists.

---

## Chapter 2. Requirement survey and analysis

**Opening:** before designing, look at existing games and research.

### 2.1 Market survey
- How commercial fighting games build their CPUs: scripted difficulty levels; Tekken's "Ghost" AI and Killer
  Instinct's "Shadow" AI as learned-from-player examples (cite official / published sources only).
- Research on AI for fighting games: the FightingICE platform and its competition; deep RL agents for Blade & Soul
  (Oh et al.); other RL fighting agents (e.g. Street Fighter II with RL, MCTS agents in FightingICE).
- What is missing: most work uses a research platform or an existing commercial game, rarely a full path from a new
  game to an agent shipped in it, and few compare PPO and DQN on the same setup.
- **Table 2.1**: comparison of existing approaches (approach, platform, learns?, playable by players?, limitation).

### 2.2 Purpose
What the game and the agents should achieve: an opponent that plays the real game rules, beats scripted CPUs, and
behaves differently from them.

### 2.3 Intended use
Versus mode (player vs CPU, CPU vs CPU for demos), Training mode with the frame meter, replays.

### 2.4 Justification for the use
Why RL instead of more scripting; why a custom game instead of FightingICE (full control of rules, frame data and
determinism, needed for an exact simulator).

### 2.5 Requirements (added: the game template has no requirements section)
- Functional: the game features (modes, controls, rounds, HUD, pause, controls rebinding, replays, sound) and the
  agent features (select PPO / DQN for either side).
- Non-functional: 60 ticks/s determinism, agent inference within one tick, Windows build, reproducible training.
- **Table 2.2**: functional requirements; **Table 2.3**: non-functional requirements.

**Closing:** requirements fixed; Chapter 3 gives the theory needed.

---

## Chapter 3. Background

**Opening:** the concepts the design and experiments rely on.

### 3.1 Fighting game concepts
Frames and ticks; startup / active / recovery; hitstun and blockstun; frame advantage; blocking (high / low);
counter hits and punishes; combos and target combos; knockdown. **Figure 3.1**: anatomy of an attack in frames.

### 3.2 Reinforcement learning
Agent, environment, MDP (states, actions, rewards, discount); policy and value functions; exploration vs
exploitation. (Sutton & Barto.)

### 3.3 Deep Q-Network (DQN)
Q-learning, function approximation, experience replay, target network, ε-greedy exploration. (Mnih et al. 2015.)

### 3.4 Proximal Policy Optimization (PPO)
Policy gradient, actor-critic, advantage and GAE, the clipped objective, on-policy updates. (Schulman et al. 2017,
2016.)

### 3.5 Training techniques
Curriculum learning (Bengio et al. 2009); self-play and fictitious self-play (Silver et al., Heinrich & Silver);
action masking; hyperparameter random search (Bergstra & Bengio 2012).

### 3.6 Tools and technologies
Unity and C#, the Unity Input System, the Unity Inference Engine; Python, PyTorch, Gymnasium, CleanRL; ONNX;
TensorBoard.

**Closing:** with these concepts, Chapter 4 designs the game.

---

## Chapter 4. Game design

**Opening:** the game the agents learn to play.

### 4.1 Game overview
A 2D one-on-one gladiator fighting game, pixel art, Roman arena theme. **Figure 4.1**: in-game screenshot.

### 4.2 Gameplay
A match: first to 2 rounds, 100 s rounds, KO or time out; what a player does in a round (space control, poke,
block, punish).

### 4.3 Mechanics
#### 4.3.1 Rules
Rounds, timer, draws (both win the round), time-out by health fraction.
#### 4.3.2 Model of the game universe
Arena with walls, body collision and pushing, facing, 60-tick deterministic stepping.
#### 4.3.3 Character actions
Walk, crouch, block (standing / crouching), Stab (mid), Low Stab (low), the follow-up Shield Bash (target combo,
knockdown). **Table 4.1**: frame data of every attack (startup, active, recovery, damage, advantage on hit / block).
Hit types: normal, counter, punish counter; chip damage; pushback and corner pushback; knockdown phases.
#### 4.3.4 Screen flow
Menu → mode select → character select (controller per side) → fight → match end (Retry / Quit); pause; controls;
replays. **Figure 4.2**: screen flow diagram.
#### 4.3.5 Game options
Versus / Training, controller per side (Player, scripted CPU, PPO, DQN), key rebinding, music and effects volume.
#### 4.3.6 Feedback for the player
Health bars with damage trail, round HUD and announcements, sound effects per event, frame meter in Training.

### 4.4 Control
Default keys and the rebinding page. **Table 4.2**: controls.

### 4.5 Story and narrative
Short: gladiators in a Roman arena (the murmillo type).

### 4.6 Game world
The arena, the art style, music and sound.

### 4.7 Characters and opponents
Myrmillo; the Training dummy; the scripted CPU (its rules and follow-up chances); the PPO and DQN agents (detailed
in Chapter 5).

### 4.8 Levels
One arena (mirror matches); the reason (fair comparison, scope).

### 4.9 User interface
Main menu, character select, fight HUD, pause menu, controls page, replays page, match end. **Figures 4.3–4.8**.

**Closing:** the game is defined; Chapter 5 builds it and trains the agents.

---

## Chapter 5. Development and evaluation

**Opening:** how the game and the agents were built, and how well they work.

### 5.1 Technical overview
Two parts: the Unity game and the Python training pipeline, joined by match logs (Unity → Python, for checking) and
ONNX models (Python → Unity). **Figure 5.1**: overall system diagram.

### 5.2 Architecture design
#### 5.2.1 Software architecture selection
A fixed-tick simulation separate from rendering; components and ScriptableObject data; controllers behind one
interface (`IFighterController`) so a player, the scripted CPU and an agent are interchangeable.
#### 5.2.2 Overall design
**Figure 5.2**: game architecture (RoundManager, BaseFighter / Fighter, controllers, HUD, recorder, sound).
#### 5.2.3 Detailed package design
**Figure 5.3**: class diagram of the main scripts.

### 5.3 Detailed design
#### 5.3.1 The tick engine
One tick's phases (read commands → advance → collect hits → apply hits → move → separate bodies → commit).
**Figure 5.4**: sequence of one tick.
#### 5.3.2 Data design
CharacterData / AttackData assets; the match log format (setup, inputs per tick, events, round results, data hash).

### 5.4 Implementation
#### 5.4.1 Libraries and tools
**Table 5.1**: libraries and versions (Unity 6000.6, Input System, Inference Engine, Python, PyTorch, Gymnasium,
CleanRL).
#### 5.4.2 The Python simulator and parity testing
Port of the engine; replaying Unity logs; the float32 rounding found and fixed (summary, details in Chapter 6).
#### 5.4.3 The RL environment (the MDP)
Observations (47 values, **Table 5.2**), actions (PPO branches [3,2,3], DQN 18 joint actions, masking), rewards
(**Table 5.3**), episode length, the opponent profile.
#### 5.4.4 Training setup
The opponents (dummies, scripted CPUs, hard CPUs, self-play), the six-stage curriculum (**Table 5.4**), PPO and DQN
settings from the hyperparameter search (**Table 5.5**), training time.
#### 5.4.5 Using the agents in the game
ONNX export, `NeuralOpponent`, observations built in C#; the check that Unity's outputs match PyTorch.
#### 5.4.6 Achievement
What was built: features completed against the requirements of 2.5 (**Table 5.6**), lines of code / scripts, models.

### 5.5 Results
#### 5.5.1 Training
Curriculum progress and training curves (**Figure 5.5**), hyperparameter search results (**Figure 5.6**).
#### 5.5.2 Against scripted opponents
Win rates against the 8 opponents (**Figure 5.7**, **Table 5.7**).
#### 5.5.3 PPO against DQN
Head-to-head results with 95% confidence intervals (**Figure 5.8**); 3M vs 2M checkpoints.
#### 5.5.4 Play style
Attacks, blocks, low-attack share, follow-ups, round length (**Figure 5.9**).
#### 5.5.5 Human play tests
Players against PPO, DQN and the scripted CPU: win rates and questionnaire (difficulty, fun, human-likeness).

### 5.6 Testing
Parity tests (86/86 logs), unit tests (30/30), the Unity inference check, manual game test cases (**Table 5.8**).

### 5.7 Deployment
The Windows build: requirements, size, how to run, where logs are saved.

**Closing:** the game works and the agents beat scripted CPUs; Chapter 6 details the main problems solved.

---

## Chapter 6. Solution and contribution

**Opening:** the hardest problems met, each as problem → solution → result.

### 6.1 A simulator that is exactly the game
Problem: training in Unity is real time and too slow; a separate simulator can drift from the game. Solution: a
Python port checked against recorded matches, down to float32 rounding (Mono's double precision, the physics body's
centre of mass, collider bounds). Result: every recorded match reproduced bit for bit.

### 6.2 Making the agents block
Problem: the agents learned to trade hits instead of blocking (PPO blocked 17% of attacks). Solution: separate
dummy stages in the curriculum, an opponent that punishes unsafe attacks, and a 1.5× penalty on unblocked hits.
Result: PPO blocks about 30%, DQN wins against the block dummy with real hits.

### 6.3 Curriculum and self-play without forgetting
Problem: scripted opponents stop separating the agents; long self-play made DQN forget the block dummy. Solution:
a six-stage curriculum ending in self-play with a snapshot pool and scripted rounds mixed in; judging self-play by
head-to-head matches, not training return. Result and remaining limitation.

### 6.4 Running the agents inside the game
Problem: the agent must see the same observations and act within one tick in Unity. Solution: shared observation
code, ONNX, a check against PyTorch. Result: outputs within 7e-6, same action on every test observation.

**Closing:** the contributions; Chapter 7 concludes.

---

## Chapter 7. Conclusion and future work

### 7.1 Conclusion
What was achieved, with numbers (features completed, parity, win rates, head to head, play tests); what was learned
comparing PPO and DQN; limitations (one training seed, one character, tuning on the old reward, no local two-player).

### 7.2 Future work
More moves (Lunge, hop stab), dashes and a back dash; more characters; several seeds per algorithm; league play
between agents; adapting to the player during a match; difficulty levels from checkpoints.

---

## References
Books and papers only (no Wikipedia, slides or blogs), in the template's format. Planned core list: Sutton & Barto
(2018); Mnih et al. (2015) DQN; Schulman et al. (2017) PPO; Schulman et al. (2016) GAE; Huang et al. (2022) CleanRL;
Bengio et al. (2009) curriculum learning; Silver et al. (2017/2018) self-play; Heinrich & Silver (2016) fictitious
self-play; Bergstra & Bengio (2012) random search; Lu et al. (2013) FightingICE; Oh et al. (2021) Blade & Soul agents;
Towers et al. (2024) Gymnasium; Paszke et al. (2019) PyTorch.

## Appendix
- A. Full frame data and character settings
- B. Full hyperparameters of both algorithms and the search space
- C. Full evaluation tables (every opponent, every metric)
- D. Play test questionnaire and raw answers
- E. Asset credits (sound, fonts) and licences
