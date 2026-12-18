using System.Collections.Generic;
using Unity.InferenceEngine;
using UnityEngine;

// A trained RL agent as a controller (either side, against a player or another AI): a PPO or DQN network trained in Python (rl/, CleanRL) and exported to ONNX
// (rl/export_onnx.py -> Assets/Resources/Models). Like every controller it only answers GetCommand, so it plays by
// exactly the same rules as a human or the scripted CPU.
//
// It reproduces the training environment (rl/fightenv/env.py):
//   - a decision every `decisionPeriod` ticks (4), held in between; an attack press is held until it comes out
//   - observations from FighterObservations (the same 47 numbers), including the OpponentProfile
//   - PPO: one choice per branch (move / crouch / attack) from the actor's logits, the follow-up masked when
//     unavailable, sampled (as in training and evaluation) or the most likely one
//   - DQN: the joint action (18) with the highest Q value; an unavailable follow-up is played as "no attack"
// The network runs on the CPU with Unity's Inference Engine: one small forward pass per decision (15 per second).
public class NeuralOpponent : MonoBehaviour, IFighterController
{
    public enum Algorithm { PPO, DQN }

    [SerializeField] private ModelAsset model;
    [SerializeField] private Algorithm algorithm = Algorithm.PPO;
    [Tooltip("A new decision every N ticks. Must match training (4)")]
    [SerializeField, Min(1)] private int decisionPeriod = 4;
    [Tooltip("PPO: pick each action at random with the policy's probabilities (how it was trained and evaluated). " +
             "Off: always the most likely action (more predictable)")]
    [SerializeField] private bool samplePolicy = true;
    [Tooltip("Must match training (on)")]
    [SerializeField] private bool observeOpponentProfile = true;
    [SerializeField] private bool resetProfileEachRound = true;
    [Tooltip("On: a new sampling seed from the clock every match (PPO plays differently each time). " +
             "Off: Seed + side, so a test can be repeated exactly. DQN takes its best action and uses no randomness")]
    [SerializeField] private bool randomSeed = true;
    [SerializeField] private int seed = 1;

    [Header("Decision report (AgentDecisionReport)")]
    [Tooltip("When the match ends, print the agent's action probabilities (softmax) per situation to the Console")]
    [SerializeField] private bool printDecisionReport = true;
    [Tooltip("Also save every decision's probabilities to a CSV file in <project>/AgentLogs (a build: persistentDataPath)")]
    [SerializeField] private bool saveDecisionLog = true;
    [Tooltip("DQN only: softmax(Q / temperature) for the report. Its Q values are within ~0.01 of each other, so a " +
             "temperature of 1 would show almost the same probability for everything. Doesn't change how it plays")]
    [SerializeField, Min(0.0001f)] private float dqnSoftmaxTemperature = 0.01f;
    [SerializeField] private string decisionLogFolder = "AgentLogs";

    private const int MoveStay = 0, MoveForward = 1, MoveBack = 2;
    private const int AttackNone = 0, AttackPress = 1, AttackFollowUp = 2;

    private Fighter self, opponent;
    private RoundManager roundManager;
    private readonly OpponentProfile profile = new OpponentProfile();
    private readonly List<float> observations = new List<float>(FighterObservations.Size);
    private float[] input;
    private Worker worker;
    private Tensor<float> inputTensor;
    private System.Random rng;

    // the latest decision, held until the next one
    private int ticksUntilDecision;
    private int moveChoice, attackChoice;
    private bool crouchChoice;
    private int serialAtDecision;

    private AgentDecisionReport report;
    private int side = -1;   // 0 = P1, 1 = P2

    public Algorithm Kind => algorithm;
    public string ModelName => model != null ? model.name : "none";
    public int Decisions { get; private set; }
    public int Seed { get; private set; }   // the sampling seed this match uses (saved in the match log)
    public float[] LastOutput { get; private set; }   // logits (PPO) or Q values (DQN) of the last decision

    // MatchSetup calls this after spawning: the fighter this network controls, its opponent, their RoundManager
    public void Init(Fighter me, Fighter opp, RoundManager manager, ModelAsset asset, Algorithm algo, int seedOffset = 0)
    {
        Release();
        self = me;
        opponent = opp;
        roundManager = manager;
        model = asset;
        algorithm = algo;
        Seed = randomSeed ? RandomSeed.FromClock() : seed + seedOffset;   // two networks in one match don't sample alike
        rng = new System.Random(Seed);
        worker = new Worker(ModelLoader.Load(model), BackendType.CPU);
        input = new float[FighterObservations.Size];
        inputTensor = new Tensor<float>(new TensorShape(1, FighterObservations.Size));

        if (roundManager != null)
        {
            roundManager.RoundStarted += OnRoundStarted;
            roundManager.MatchStarted += OnMatchStarted;
            roundManager.MatchEnded += OnMatchEnded;
        }
        side = seedOffset;   // MatchSetup passes the side (0 = P1, 1 = P2); checked again in NewReport
        if (opponent != null) opponent.HitReceived += OnOpponentHit;
        if (self != null) self.HitReceived += OnSelfHit;
        profile.Reset(opponent);
        ClearChoices();
        NewReport();
    }

    private void OnRoundStarted(int round)
    {
        if (resetProfileEachRound) profile.Reset(opponent);
        ClearChoices();
    }

    private void OnMatchStarted()
    {
        profile.Reset(opponent);
        NewReport();
    }

    private void NewReport()
    {
        if (roundManager != null)   // the fighters are registered with the RoundManager after Init
            for (int i = 0; i < roundManager.FighterCount; i++)
                if (roundManager.GetFighter(i) == self) side = i;
        string who = side >= 0 ? "P" + (side + 1) : "?";
        report = new AgentDecisionReport($"{algorithm} agent ({who}, {ModelName})", $"{who}_{algorithm}_{ModelName}",
                                         algorithm == Algorithm.DQN, dqnSoftmaxTemperature);
    }

    private void OnMatchEnded(int winner)
    {
        if (report == null || report.Decisions == 0 || (!printDecisionReport && !saveDecisionLog)) return;
        string result = winner == -1 ? "The match was a draw" : $"P{winner + 1} won the match " +
                        $"{roundManager.Wins(0)}-{roundManager.Wins(1)}" + (winner == side ? " (this agent)" : "");
        string path = null;
        if (saveDecisionLog)
            path = report.Save(Application.isEditor
                ? System.IO.Path.Combine(System.IO.Path.GetDirectoryName(Application.dataPath), decisionLogFolder)
                : System.IO.Path.Combine(Application.persistentDataPath, decisionLogFolder));
        if (printDecisionReport)
            Debug.Log(report.Summary(result) + (path != null ? "\nEvery decision: " + path : ""));
    }
    private void OnOpponentHit(BaseFighter.HitType type, AttackData atk) => profile.OnWeHitThem(type, opponent);
    private void OnSelfHit(BaseFighter.HitType type, AttackData atk) => profile.OnTheyHitUs();

    private void ClearChoices()
    {
        moveChoice = MoveStay;
        crouchChoice = false;
        attackChoice = AttackNone;
        serialAtDecision = self != null ? self.AttackSerial : 0;
        ticksUntilDecision = 0;   // decide on the first tick of the round
    }

    // ---------- every tick ----------

    public FighterCommand GetCommand(BaseFighter me)
    {
        FighterCommand cmd = FighterCommand.None;
        if (self == null || opponent == null || worker == null) return cmd;

        // Decide on the state at the start of the tick (before the profile sees this tick), as in training
        if (--ticksUntilDecision <= 0)
        {
            ticksUntilDecision = decisionPeriod;
            Decide();
        }
        profile.Tick(self, opponent);

        float dx = opponent.transform.position.x - self.transform.position.x;
        float toward = dx > 0f ? 1f : dx < 0f ? -1f : (self.FacingRight ? 1f : -1f);
        cmd.moveX = moveChoice == MoveForward ? toward : moveChoice == MoveBack ? -toward : 0f;   // back = block
        cmd.crouch = crouchChoice;

        // An attack press is held until it comes out (or until the next decision), as in training
        if (self.AttackSerial == serialAtDecision)
        {
            if (attackChoice == AttackPress) cmd.attack = 0;
            else if (attackChoice == AttackFollowUp) cmd.followUp = true;
        }
        return cmd;
    }

    private void Decide()
    {
        observations.Clear();
        FighterObservations.Collect(observations, self, opponent, roundManager, profile, true, observeOpponentProfile);
        observations.CopyTo(input);
        float[] y = Run(input);
        LastOutput = y;
        Decisions++;

        bool followUpOk = self.FollowUpAvailable;
        int move, crouch, attack;
        if (algorithm == Algorithm.PPO)
        {
            move = Pick(y, 0, 3, true);
            crouch = Pick(y, 3, 2, true);
            attack = Pick(y, 5, 3, followUpOk);
        }
        else
        {
            int a = ArgMax(y, 0, y.Length);   // joint action = move * 6 + crouch * 3 + attack
            move = a / 6;
            crouch = (a / 3) % 2;
            attack = a % 3;
        }
        if (attack == AttackFollowUp && !followUpOk) attack = AttackNone;   // as the Python env does

        if (report != null && (printDecisionReport || saveDecisionLog) && roundManager != null)
            report.Add(roundManager.RoundNumber, roundManager.MatchTick, roundManager.TimeLeftSeconds,
                       AgentDecisionReport.Situation(self, opponent), followUpOk, y,
                       report.Probabilities(y, followUpOk), move, crouch, attack);

        moveChoice = move;
        crouchChoice = crouch == 1;
        attackChoice = attack;
        serialAtDecision = self.AttackSerial;
    }

    // One forward pass: 47 observations in, the network's output (8 logits or 18 Q values) out
    public float[] Run(float[] obs)
    {
        inputTensor.Upload(obs);
        worker.Schedule(inputTensor);
        var output = worker.PeekOutput() as Tensor<float>;
        return output.DownloadToArray();
    }

    // A choice from one branch of the logits: sampled with the softmax probabilities, or the largest.
    // With lastAllowed false, the branch's last choice (the follow-up) is left out.
    private int Pick(float[] logits, int start, int count, bool lastAllowed)
    {
        int n = lastAllowed ? count : count - 1;
        if (!samplePolicy) return ArgMax(logits, start, n) - start;
        float max = float.NegativeInfinity;
        for (int i = 0; i < n; i++) max = Mathf.Max(max, logits[start + i]);
        double sum = 0;
        for (int i = 0; i < n; i++) sum += System.Math.Exp(logits[start + i] - max);
        double r = rng.NextDouble() * sum;
        for (int i = 0; i < n; i++)
        {
            r -= System.Math.Exp(logits[start + i] - max);
            if (r <= 0) return i;
        }
        return n - 1;
    }

    private static int ArgMax(float[] v, int start, int count)
    {
        int best = start;
        for (int i = start + 1; i < start + count; i++) if (v[i] > v[best]) best = i;
        return best;
    }

    // ---------- clean-up ----------

    private void Release()
    {
        if (roundManager != null)
        {
            roundManager.RoundStarted -= OnRoundStarted;
            roundManager.MatchStarted -= OnMatchStarted;
            roundManager.MatchEnded -= OnMatchEnded;
        }
        if (opponent != null) opponent.HitReceived -= OnOpponentHit;
        if (self != null) self.HitReceived -= OnSelfHit;
        worker?.Dispose();
        inputTensor?.Dispose();
        worker = null;
        inputTensor = null;
    }

    private void OnDestroy() => Release();

    // ---------- loading a model and testing it ----------

    // The network file for an opponent type: Assets/Resources/Models/fighter_ppo.onnx / fighter_dqn.onnx
    public static string ResourcePath(Algorithm algo) => algo == Algorithm.PPO ? "Models/fighter_ppo" : "Models/fighter_dqn";

    // A standalone runner for tests: loads a model and runs single observations through it
    public static float[] RunOnce(ModelAsset asset, float[] obs)
    {
        using var w = new Worker(ModelLoader.Load(asset), BackendType.CPU);
        using var t = new Tensor<float>(new TensorShape(1, obs.Length), obs);
        w.Schedule(t);
        return (w.PeekOutput() as Tensor<float>).DownloadToArray();
    }
}
