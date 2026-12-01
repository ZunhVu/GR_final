using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;
using Unity.MLAgents.Sensors;
using UnityEngine;
using UnityEngine.InputSystem;

// The RL agent. It is a controller like PlayerController or ScriptedCPU: it never moves the fighter itself,
// it only answers GetCommand every tick, so it plays by exactly the same rules as everyone else.
//
//   Episode      = one round (EndEpisode when the round ends: KO, double KO or time out)
//   Decision     = every DecisionPeriod ticks (Decision Requester, 4 = 15 decisions per second); held in between
//   Actions      = 3 branches: move (stay / forward / back), crouch (no / yes), attack (none / attack / follow-up)
//   Observations = ObservationSize numbers: time and health, distances, both fighters' state, the follow-up,
//                  and the opponent's habits (OpponentProfile, the "short-term memory")
//   Rewards      = + damage dealt, - damage taken (as a share of max health), +1 win / -1 loss at the end of the round,
//                  -0.5 for a draw by time-out (same health), 0 for a double K.O.
//
// Put it on its own GameObject (not the fighter prefab). MatchSetup gives it its fighter through Bind().
// The Behavior Parameters (observation size, action branches) are filled in by code, so they always match.
[RequireComponent(typeof(DecisionRequester))]
public class FighterAgent : Agent, IFighterController
{
    public enum MoveSet
    {
        OneMove,     // only the standing Stab: crouching attacks and the follow-up are blocked (crouch-blocking still works)
        ThreeMoves,  // Stab, low stab (attack while crouching) and the follow-up
    }

    public const string DefaultBehaviorName = "Fighter";
    // 3 general + 5 distances + 2 x 14 per fighter + 4 follow-up + the opponent profile (see FighterObservations)
    public const int ObservationSize = FighterObservations.Size;

    // action branches
    private const int MoveBranch = 0, CrouchBranch = 1, AttackBranch = 2;
    private const int MoveStay = 0, MoveForward = 1, MoveBack = 2;
    private const int AttackNone = 0, AttackPress = 1, AttackFollowUp = 2;

    [Header("experiment")]
    [SerializeField] private MoveSet moveSet = MoveSet.ThreeMoves;
    [Tooltip("A new decision every N ticks (4 = 15 per second). Applied to the Decision Requester")]
    [SerializeField, Min(1)] private int decisionPeriod = 4;
    [Tooltip("Observe the opponent's habits (OpponentProfile). Off: those observations are always 0, " +
             "to compare an agent that can read the opponent with one that can't")]
    [SerializeField] private bool observeOpponentProfile = true;
    [Tooltip("Forget the opponent's habits at the start of every round. Off: only at the start of every match")]
    [SerializeField] private bool resetProfileEachRound = true;

    [Header("rewards")]
    [Tooltip("Reward per full health bar of damage dealt (damage / opponent's max health x this)")]
    [SerializeField] private float damageDealtReward = 1f;
    [Tooltip("Penalty per full health bar of damage taken")]
    [SerializeField] private float damageTakenPenalty = 1f;
    [SerializeField] private float winReward = 1f;
    [SerializeField] private float lossPenalty = 1f;
    [Tooltip("Reward for a round drawn by time-out (both alive, same health). Negative: waiting it out is not a result")]
    [SerializeField] private float timeoutDrawReward = -0.5f;
    [Tooltip("Reward for a round drawn by a double K.O.")]
    [SerializeField] private float doubleKOReward = 0f;
    [Tooltip("Small extra reward for knocking the opponent down (0 = off). Only if the agent never discovers the follow-up")]
    [SerializeField] private float knockdownBonus = 0f;

    private Fighter self, opponent;
    private RoundManager roundManager;
    private readonly OpponentProfile profile = new OpponentProfile();
    private readonly System.Collections.Generic.List<float> observationBuffer =
        new System.Collections.Generic.List<float>(FighterObservations.Size);

    // the latest decision, held until the next one
    private int moveChoice, attackChoice;
    private bool crouchChoice;
    private int serialAtDecision;    // own AttackSerial when the decision was made: once it changes, the press is used up

    public MoveSet Moves => moveSet;
    public Fighter Self => self;
    public OpponentProfile Profile => profile;

    // ---------- setup ----------

    protected override void Awake()
    {
        // Fill in the Behavior Parameters from code, so the observation size and the action branches can't be wrong
        BehaviorParameters bp = GetComponent<BehaviorParameters>();
        bp.BrainParameters.VectorObservationSize = ObservationSize;
        bp.BrainParameters.NumStackedVectorObservations = 1;
        bp.BrainParameters.ActionSpec = ActionSpec.MakeDiscrete(3, 2, 3);
        if (string.IsNullOrEmpty(bp.BehaviorName) || bp.BehaviorName == "My Behavior") bp.BehaviorName = DefaultBehaviorName;

        DecisionRequester dr = GetComponent<DecisionRequester>();
        dr.DecisionPeriod = decisionPeriod;
        dr.DecisionStep = 0;
        dr.TakeActionsBetweenDecisions = false;   // a decision is held by GetCommand, not repeated by ML-Agents
        base.Awake();
    }

    public override void Initialize()
    {
        AgentStepper.Ensure();
        MaxStep = 0;   // episodes end with the round, never by a step limit
    }

    // MatchSetup calls this after spawning: the fighter this agent controls, its opponent and their RoundManager
    public void Bind(Fighter me, Fighter opp, RoundManager manager)
    {
        Unbind();
        self = me;
        opponent = opp;
        roundManager = manager;
        if (roundManager != null)
        {
            roundManager.RoundEnded += OnRoundEnded;
            roundManager.HitApplied += OnHitApplied;
            roundManager.MatchStarted += OnMatchStarted;
        }
        if (opponent != null) opponent.HitReceived += OnOpponentHit;
        if (self != null) self.HitReceived += OnSelfHit;
        profile.Reset(opponent);
        ClearChoices();
    }

    private void Unbind()
    {
        if (roundManager != null)
        {
            roundManager.RoundEnded -= OnRoundEnded;
            roundManager.HitApplied -= OnHitApplied;
            roundManager.MatchStarted -= OnMatchStarted;
        }
        if (opponent != null) opponent.HitReceived -= OnOpponentHit;
        if (self != null) self.HitReceived -= OnSelfHit;
    }

    protected override void OnDisable()
    {
        Unbind();
        base.OnDisable();
    }

    public override void OnEpisodeBegin()
    {
        if (resetProfileEachRound) profile.Reset(opponent);
        ClearChoices();
    }

    private void OnMatchStarted() => profile.Reset(opponent);

    private void ClearChoices()
    {
        moveChoice = MoveStay;
        crouchChoice = false;
        attackChoice = AttackNone;
        serialAtDecision = self != null ? self.AttackSerial : 0;
    }

    // ---------- observations ----------

    public override void CollectObservations(VectorSensor sensor)
    {
        if (self == null || opponent == null || roundManager == null)
        {
            for (int i = 0; i < ObservationSize; i++) sensor.AddObservation(0f);
            return;
        }

        // Everything is seen from this fighter's side: + = toward the opponent, so the same policy works on both sides.
        // The numbers come from FighterObservations, shared with NeuralOpponent (and mirrored by rl/fightenv).
        observationBuffer.Clear();
        FighterObservations.Collect(observationBuffer, self, opponent, roundManager, profile,
                                    moveSet == MoveSet.ThreeMoves, observeOpponentProfile);
        sensor.AddObservation(observationBuffer);
    }

    // ---------- actions ----------

    public override void WriteDiscreteActionMask(IDiscreteActionMask actionMask)
    {
        // The follow-up only when it can actually come out, and never for the 1-move agent
        bool followUpOk = moveSet == MoveSet.ThreeMoves && self != null && self.FollowUpAvailable;
        actionMask.SetActionEnabled(AttackBranch, AttackFollowUp, followUpOk);
    }

    public override void OnActionReceived(ActionBuffers actions)
    {
        var d = actions.DiscreteActions;
        moveChoice = d[MoveBranch];
        crouchChoice = d[CrouchBranch] == 1;
        attackChoice = d[AttackBranch];
        if (attackChoice == AttackFollowUp && (moveSet != MoveSet.ThreeMoves)) attackChoice = AttackNone;
        serialAtDecision = self != null ? self.AttackSerial : 0;
    }

    // Called by the fighter every tick: turns the held decision into this tick's command
    public FighterCommand GetCommand(BaseFighter me)
    {
        FighterCommand cmd = FighterCommand.None;
        if (self == null || opponent == null) return cmd;

        profile.Tick(self, opponent);   // watch the opponent every tick

        float dx = opponent.transform.position.x - self.transform.position.x;
        float toward = dx > 0f ? 1f : dx < 0f ? -1f : (self.FacingRight ? 1f : -1f);
        cmd.moveX = moveChoice == MoveForward ? toward : moveChoice == MoveBack ? -toward : 0f;   // back = block
        cmd.crouch = crouchChoice;

        // An attack press is held until it comes out (or until the next decision), like a short input buffer
        bool pressUsed = self.AttackSerial != serialAtDecision;
        if (!pressUsed)
        {
            if (attackChoice == AttackPress)
            {
                cmd.attack = 0;
                if (moveSet == MoveSet.OneMove) cmd.crouch = false;   // 1-move: attacking always gives the standing Stab
            }
            else if (attackChoice == AttackFollowUp) cmd.followUp = true;
        }
        return cmd;
    }

    // ---------- rewards ----------

    private void OnHitApplied(BaseFighter.PendingHit h, BaseFighter.HitType type, int damage)
    {
        if (h.attacker == self && h.target is BaseFighter t && t.FighterHealth != null && t.FighterHealth.Max > 0)
        {
            AddReward(damageDealtReward * damage / t.FighterHealth.Max);
            if (knockdownBonus != 0f && t.IsKnockedDown && type != BaseFighter.HitType.Blocked) AddReward(knockdownBonus);
        }
        else if (h.target == self && self.FighterHealth != null && self.FighterHealth.Max > 0)
        {
            AddReward(-damageTakenPenalty * damage / self.FighterHealth.Max);
        }
    }

    private void OnRoundEnded(int winner)
    {
        int me = IndexInRound();
        if (winner >= 0 && me >= 0) AddReward(winner == me ? winReward : -lossPenalty);
        else if (winner == -1 && me >= 0)
            AddReward(roundManager != null && roundManager.LastRoundReason == "TIME" ? timeoutDrawReward : doubleKOReward);
        EndEpisode();
    }

    private int IndexInRound()
    {
        for (int i = 0; i < roundManager.FighterCount; i++)
            if (roundManager.GetFighter(i) == self) return i;
        return -1;
    }

    private void OnOpponentHit(BaseFighter.HitType type, AttackData atk) => profile.OnWeHitThem(type, opponent);
    private void OnSelfHit(BaseFighter.HitType type, AttackData atk) => profile.OnTheyHitUs();

    // ---------- playing it yourself (Behavior Type = Heuristic Only), to test the setup ----------

    public override void Heuristic(in ActionBuffers actionsOut)
    {
        var d = actionsOut.DiscreteActions;
        Keyboard k = Keyboard.current;
        if (k == null || self == null) return;
        float screen = (k.dKey.isPressed ? 1f : 0f) - (k.aKey.isPressed ? 1f : 0f);
        float toward = opponent != null && opponent.transform.position.x < self.transform.position.x ? -1f : 1f;
        d[MoveBranch] = screen == 0f ? MoveStay : screen == toward ? MoveForward : MoveBack;
        d[CrouchBranch] = k.sKey.isPressed ? 1 : 0;
        d[AttackBranch] = !k.jKey.isPressed ? AttackNone : self.FollowUpAvailable && moveSet == MoveSet.ThreeMoves ? AttackFollowUp : AttackPress;
    }
}
