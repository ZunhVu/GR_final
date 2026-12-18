using Unity.InferenceEngine;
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

    [Header("menu")]
    [SerializeField] private string menuScene = "CharacterSelect";   // Escape goes back here (only when there is no PauseMenu)

    public Fighter P1 { get; private set; }
    public Fighter P2 { get; private set; }

    private void Awake()
    {
        if (ReplaySession.IsActive) { BuildReplay(); return; }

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
        // at most one Player). Training: the player against the dummy.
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

        AssignController(P1, P2, p1Type, 0);

        if (mode == GameMode.Training)
        {
            TrainingDummy dummy = GetOrAdd<TrainingDummy>(P2);
            dummy.enabled = true;
            dummy.Init(P1, dummyStartState);
            P2.SetController(dummy);
        }
        else AssignController(P2, P1, p2Type, 1);

        FinishSetup(c1, c2, mode == GameMode.Training);
    }

    // Colours, health bars, and the round manager starts the match
    private void FinishSetup(CharacterData c1, CharacterData c2, bool training)
    {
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
            roundManager.SetTrainingMode(training);   // before the match starts
            roundManager.SetFighters(P1, P2);
        }
    }

    // A replay (picked on the Replays page): the same characters at the same start positions, with the rules the
    // match was recorded with, and both sides played by ReplayController (the recorded inputs, tick by tick).
    // ReplayPlayer (on the Canvas) restarts rounds where the recording did and shows the end of the replay.
    private void BuildReplay()
    {
        MatchRecorder.MatchLog log = ReplaySession.Log;
        CharacterData c1 = ReplaySession.P1, c2 = ReplaySession.P2;

        P1 = Spawn(c1, p1Spawn, true, "P1");
        P2 = Spawn(c2, p2Spawn, false, "P2");
        if (P1 == null || P2 == null) return;
        P1.SetOpponent(P2);
        P2.SetOpponent(P1);

        Fighter[] both = { P1, P2 };
        for (int i = 0; i < 2; i++)
        {
            MatchRecorder.PlayerInfo info = log.players[i];
            Vector3 spawn = both[i].transform.position;
            both[i].SetStart(new Vector2(info.startX, spawn.y), info.startFacingRight);
            DisableControllers(both[i]);
            both[i].SetController(new ReplayController(log.inputs, i, roundManager));
        }

        int tps = Mathf.RoundToInt(1f / Time.fixedDeltaTime);
        if (log.rules.ticksPerSecond > 0 && log.rules.ticksPerSecond != tps)
            Debug.LogWarning($"Replay: recorded at {log.rules.ticksPerSecond} ticks per second, the game now runs {tps}: it won't match");

        bool training = log.players[0].controller == "TrainingDummy" || log.players[1].controller == "TrainingDummy";
        if (roundManager != null)
        {
            roundManager.AllowManualRestart = false;
            roundManager.ApplyRules(log.rules.roundTicks, log.rules.roundsToWin, log.rules.introTicks,
                                    log.rules.roundOverTicks, log.rules.matchOverTicks);
        }
        FinishSetup(c1, c2, training);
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

    private PauseMenu pauseMenu;
    private bool lookedForPauseMenu;

    // Escape leaves for the character select, but only in a scene without a pause menu:
    // with one, Escape opens the pause menu instead (its Character Select button does this).
    private void Update()
    {
        if (!lookedForPauseMenu) { pauseMenu = FindAnyObjectByType<PauseMenu>(); lookedForPauseMenu = true; }
        if (pauseMenu != null) return;
        if (Keyboard.current == null || !Keyboard.current.escapeKey.wasPressedThisFrame) return;
        if (ReplaySession.IsActive) ReplayPlayer.LeaveToMenu("Menu");   // a replay goes back to the Replays page
        else if (Application.CanStreamedLevelBeLoaded(menuScene)) SceneManager.LoadScene(menuScene);
    }
}
