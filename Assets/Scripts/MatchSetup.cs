using Unity.InferenceEngine;
using Unity.MLAgents;
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.SceneManagement;
using UnityEngine.Serialization;

// Builds the match when the fight scene starts: spawns both characters and wires up everything
// that used to be dragged in by hand (opponents, walls, controllers, health bars, round manager).
public class MatchSetup : MonoBehaviour
{
    [Header("who fights (used when the scene is played without the select screen)")]
    [SerializeField] private CharacterData defaultP1;
    [SerializeField] private CharacterData defaultP2;
    [Tooltip("Training = against the dummy, Versus = against the CPU")]
    [FormerlySerializedAs("defaultP2Type")]
    [SerializeField] private GameMode defaultMode = GameMode.Versus;
    [Tooltip("The dummy's starting state (switch it in the fight with 1 / 2 / 3)")]
    [SerializeField] private TrainingDummy.State dummyStartState = TrainingDummy.State.Idle;
    [Tooltip("Versus: who controls each side when the scene is played without the select screen")]
    [SerializeField] private ControllerType defaultP1Controller = ControllerType.Player;
    [SerializeField] private ControllerType defaultP2Controller = ControllerType.ScriptedCPU;

    [Header("trained networks (a side played by the PPO / DQN agent)")]
    [Tooltip("Empty = Resources/Models/fighter_ppo (written by rl/export_onnx.py)")]
    [SerializeField] private ModelAsset ppoModel;
    [Tooltip("Empty = Resources/Models/fighter_dqn (written by rl/export_onnx.py)")]
    [SerializeField] private ModelAsset dqnModel;

    [Header("scene")]
    [SerializeField] private Transform p1Spawn;
    [SerializeField] private Transform p2Spawn;
    [SerializeField] private Collider2D leftWall;
    [SerializeField] private Collider2D rightWall;
    [SerializeField] private HealthBar p1HealthBar;
    [SerializeField] private HealthBar p2HealthBar;
    [SerializeField] private RoundManager roundManager;
    [SerializeField] private InputActionAsset playerActions;

    [Header("RL agents (optional)")]
    [Tooltip("An agent (FighterAgent on its own object) that plays P1 instead of the human")]
    [SerializeField] private FighterAgent p1Agent;
    [Tooltip("An agent that plays P2 instead of the dummy / CPU (self-play)")]
    [SerializeField] private FighterAgent p2Agent;
    [Tooltip("RL training arena: no pauses, automatic restarts, no frame advantage log (RoundManager.ConfigureForAgentTraining)")]
    [SerializeField] private bool agentTrainingArena = false;
    [Tooltip("Training arena: P2's opponent changes per round with the trainer's 'opponent_stage' parameter " +
             "(curriculum): 0 dummy Idle, 1 dummy Block or Attack, 2 CPU with a random style each round")]
    [SerializeField] private bool curriculumOpponent = true;
    [Tooltip("Stage used when no trainer sets 'opponent_stage' (e.g. pressing Play to test)")]
    [SerializeField, Range(0, 2)] private int defaultOpponentStage = 2;
    [Tooltip("Chance each round to use an earlier stage again, so earlier lessons aren't forgotten")]
    [SerializeField, Range(0f, 1f)] private float earlierStageChance = 0.1f;

    [Header("menu")]
    [SerializeField] private string menuScene = "CharacterSelect";   // Escape goes back here

    public Fighter P1 { get; private set; }
    public Fighter P2 { get; private set; }

    private TrainingDummy p2Dummy;
    private ScriptedCPU p2Cpu;
    private System.Random stageRng;
    private static int arenaCounter;

    private void Awake()
    {
        CharacterData c1 = MatchSettings.HasPicks ? MatchSettings.p1 : defaultP1;
        CharacterData c2 = MatchSettings.HasPicks ? MatchSettings.p2 : defaultP2;
        GameMode mode = MatchSettings.HasPicks ? MatchSettings.mode : defaultMode;
        if (c1 == null || c2 == null)
        {
            Debug.LogError("MatchSetup: no characters picked and no defaults set");
            return;
        }

        P1 = Spawn(c1, p1Spawn, true, "P1");
        P2 = Spawn(c2, p2Spawn, false, "P2");
        if (P1 == null || P2 == null) return;

        P1.SetOpponent(P2);
        P2.SetOpponent(P1);

        // Who controls each side. Versus: the select screen's picks (Player, Scripted CPU, PPO or DQN on either side,
        // at most one Player). Training: the player against the dummy. An ML-Agents agent (p1Agent / p2Agent) overrides.
        // Only the chosen controller stays enabled on each fighter.
        DisableControllers(P1);
        DisableControllers(P2);
        ControllerType p1Type = MatchSettings.HasPicks ? MatchSettings.p1Controller : defaultP1Controller;
        ControllerType p2Type = MatchSettings.HasPicks ? MatchSettings.p2Controller : defaultP2Controller;
        if (mode == GameMode.Training) p1Type = ControllerType.Player;
        if (p1Type == ControllerType.Player && p2Type == ControllerType.Player)
        {
            Debug.LogWarning("MatchSetup: both sides were set to Player; P2 is the scripted CPU instead");
            p2Type = ControllerType.ScriptedCPU;
        }

        if (p1Agent != null)
        {
            P1.SetController(p1Agent);
            p1Agent.Bind(P1, P2, roundManager);
        }
        else AssignController(P1, P2, p1Type, 0);

        if (p2Agent != null)
        {
            P2.SetController(p2Agent);
            p2Agent.Bind(P2, P1, roundManager);
        }
        else if (agentTrainingArena && curriculumOpponent)
        {
            // Both are ready; ChooseOpponent picks one at the start of every round
            p2Dummy = GetOrAdd<TrainingDummy>(P2);
            p2Dummy.Init(P1, TrainingDummy.State.Idle);
            p2Cpu = GetOrAdd<ScriptedCPU>(P2);
            p2Cpu.Init(P1);
            p2Cpu.RandomizeEachRound = true;
            p2Dummy.enabled = false;
            p2Cpu.enabled = false;
        }
        else if (mode == GameMode.Training)
        {
            TrainingDummy dummy = GetOrAdd<TrainingDummy>(P2);
            dummy.enabled = true;
            dummy.Init(P1, dummyStartState);
            P2.SetController(dummy);
        }
        else AssignController(P2, P1, p2Type, 1);

        // Mirror match: player 2 gets the alternate colours
        ColorPalette p2Palette = c1 == c2 ? c2.altPalette : null;
        SpriteRecolor recolor = P2.GetComponent<SpriteRecolor>();
        if (p2Palette != null && recolor == null) recolor = P2.gameObject.AddComponent<SpriteRecolor>();
        if (recolor != null) recolor.SetPalette(p2Palette);
        SpriteRecolor p1Recolor = P1.GetComponent<SpriteRecolor>();
        if (p1Recolor != null) p1Recolor.SetPalette(null);

        if (p1HealthBar != null) p1HealthBar.SetTarget(P1.FighterHealth, c1.portrait);
        if (p2HealthBar != null) p2HealthBar.SetTarget(P2.FighterHealth, c2.portrait);
        if (roundManager != null)
        {
            if (agentTrainingArena) roundManager.ConfigureForAgentTraining();
            else roundManager.SetTrainingMode(mode == GameMode.Training);   // before the match starts
            roundManager.RoundStarted += OnRoundStarted;
            roundManager.SetFighters(P1, P2);
        }
    }

    private static void DisableControllers(Fighter f)
    {
        SetEnabled<PlayerController>(f, false);
        SetEnabled<ScriptedCPU>(f, false);
        SetEnabled<TrainingDummy>(f, false);
        SetEnabled<NeuralOpponent>(f, false);
    }

    // Gives a fighter the chosen controller. A PPO / DQN side whose model is missing gets the scripted CPU.
    private void AssignController(Fighter me, Fighter other, ControllerType type, int side)
    {
        if ((type == ControllerType.PPO || type == ControllerType.DQN) && AddNeuralController(me, other, type, side)) return;
        if (type == ControllerType.Player)
        {
            PlayerController human = GetOrAdd<PlayerController>(me);
            human.enabled = true;
            human.Init(playerActions);
            me.SetController(human);
            return;
        }
        ScriptedCPU cpu = GetOrAdd<ScriptedCPU>(me);
        cpu.enabled = true;
        cpu.Init(other);
        me.SetController(cpu);
        if (me == P2) p2Cpu = cpu;   // its own "Randomize Each Round" setting still applies
    }

    // A side played by a trained network. False (and the scripted CPU is used) if the model can't be found.
    private bool AddNeuralController(Fighter me, Fighter other, ControllerType type, int side)
    {
        NeuralOpponent.Algorithm algo = type == ControllerType.PPO ? NeuralOpponent.Algorithm.PPO : NeuralOpponent.Algorithm.DQN;
        ModelAsset asset = algo == NeuralOpponent.Algorithm.PPO ? ppoModel : dqnModel;
        if (asset == null) asset = Resources.Load<ModelAsset>(NeuralOpponent.ResourcePath(algo));
        if (asset == null)
        {
            Debug.LogError($"MatchSetup: no {algo} model (Resources/{NeuralOpponent.ResourcePath(algo)}.onnx). " +
                           "Export one with rl/export_onnx.py. Using the scripted CPU instead.");
            return false;
        }
        NeuralOpponent net = GetOrAdd<NeuralOpponent>(me);
        net.enabled = true;
        net.Init(me, other, roundManager, asset, algo, side);
        me.SetController(net);
        Debug.Log($"MatchSetup: P{side + 1} is the {algo} agent ({asset.name})");
        return true;
    }

    private void OnDestroy()
    {
        if (roundManager != null) roundManager.RoundStarted -= OnRoundStarted;
    }

    // Start of every round: pick the training opponent (curriculum) and give the CPU a new style if it randomizes
    private void OnRoundStarted(int round)
    {
        if (p2Agent == null && agentTrainingArena && curriculumOpponent) ChooseOpponent();
        if (p2Cpu != null && p2Cpu.enabled && p2Cpu.RandomizeEachRound) p2Cpu.RandomizePersonality();
    }

    // Curriculum: the trainer raises 'opponent_stage' as the agent improves (see the training config file)
    //   0: dummy Idle (learn to walk in and hit)   1: dummy Block or Attack (go low, block, punish)   2: CPU, random style
    private void ChooseOpponent()
    {
        if (stageRng == null) stageRng = new System.Random(1000 + ++arenaCounter);   // a different sequence per arena
        int stage = defaultOpponentStage;
        if (Academy.IsInitialized)
            stage = Mathf.RoundToInt(Academy.Instance.EnvironmentParameters.GetWithDefault("opponent_stage", defaultOpponentStage));
        stage = Mathf.Clamp(stage, 0, 2);
        if (stage > 0 && stageRng.NextDouble() < earlierStageChance) stage = stageRng.Next(stage);   // revisit an earlier stage

        if (Academy.IsInitialized)   // shorter rounds early in training, if the trainer sets them
            roundManager.RoundTimeSeconds =
                Academy.Instance.EnvironmentParameters.GetWithDefault("round_seconds", roundManager.RoundTimeSeconds);

        bool useCpu = stage == 2;
        p2Cpu.enabled = useCpu;
        p2Dummy.enabled = !useCpu;
        if (useCpu) P2.SetController(p2Cpu);
        else
        {
            TrainingDummy.State state = stage == 0 ? TrainingDummy.State.Idle
                : stageRng.NextDouble() < 0.5 ? TrainingDummy.State.Block : TrainingDummy.State.Attack;
            p2Dummy.SetState(state);
            P2.SetController(p2Dummy);
        }
    }

    private Fighter Spawn(CharacterData character, Transform spawn, bool faceRight, string label)
    {
        if (character.prefab == null)
        {
            Debug.LogError("MatchSetup: " + character.displayName + " has no prefab");
            return null;
        }
        Vector3 pos = spawn != null ? spawn.position : Vector3.zero;
        GameObject go = Instantiate(character.prefab, pos, Quaternion.identity);
        go.name = label + " " + character.displayName;

        Fighter fighter = go.GetComponent<Fighter>();
        if (fighter == null)
        {
            Debug.LogError("MatchSetup: the prefab of " + character.displayName + " has no Fighter on its root");
            return null;
        }
        fighter.Setup(character);
        fighter.SetStage(leftWall, rightWall);
        fighter.SetStart(pos, faceRight);
        return fighter;
    }

    private static T GetOrAdd<T>(Component c) where T : Component =>
        c.GetComponent<T>() != null ? c.GetComponent<T>() : c.gameObject.AddComponent<T>();

    private static void SetEnabled<T>(Component c, bool on) where T : Behaviour
    {
        T b = c.GetComponent<T>();
        if (b != null) b.enabled = on;
    }

    private void Update()
    {
        if (Keyboard.current != null && Keyboard.current.escapeKey.wasPressedThisFrame
            && Application.CanStreamedLevelBeLoaded(menuScene))
            SceneManager.LoadScene(menuScene);
    }
}
