using Unity.MLAgents;
using UnityEngine;

// Steps ML-Agents exactly once per game tick, right BEFORE the RoundManagers run their tick.
// Without it the Academy steps itself in its own FixedUpdate, in an order Unity doesn't guarantee, so an agent
// could see the game one tick late or early. With it, every tick goes:
//   AgentStepper:  agents that are due collect observations and decide (every DecisionPeriod ticks)
//   RoundManagers: fighters read their commands (the agents' latest decision) and play the tick
//
// FighterAgent adds one to the scene by itself if there isn't one. While a trainer (mlagents-learn) is
// connected it also turns the chatty logs off and lets the game run as fast as the trainer asks.
[DefaultExecutionOrder(-1000)]   // before RoundManager and everything else
public class AgentStepper : MonoBehaviour
{
    [Tooltip("Turn GameLog off while training (every hit is logged otherwise, which slows training a lot)")]
    [SerializeField] private bool silenceLogsWhenTraining = true;

    private static AgentStepper instance;

    // Makes sure a scene with agents has exactly one stepper
    public static void Ensure()
    {
        if (instance != null) return;
        instance = FindAnyObjectByType<AgentStepper>();
        if (instance == null) instance = new GameObject("AgentStepper").AddComponent<AgentStepper>();
    }

    private void Awake()
    {
        if (instance != null && instance != this) { Destroy(this); return; }
        instance = this;
        Academy.Instance.AutomaticSteppingEnabled = false;   // from now on, only FixedUpdate below steps it
    }

    private void Start()
    {
        if (!Academy.Instance.IsCommunicatorOn) return;   // playing with a trained model, not training
        if (silenceLogsWhenTraining) GameLog.Enabled = false;
        // RoundManager caps catch-up at a few ticks per frame for smooth play; training runs many ticks per frame
        Time.maximumDeltaTime = 1f / 3f;
    }

    private void FixedUpdate() => Academy.Instance.EnvironmentStep();

    private void OnDestroy()
    {
        if (instance != this) return;
        instance = null;
        GameLog.Enabled = true;
        if (Academy.IsInitialized) Academy.Instance.AutomaticSteppingEnabled = true;
    }
}
