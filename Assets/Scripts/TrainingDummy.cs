using UnityEngine;
using UnityEngine.InputSystem;

// A practice opponent with a fixed behaviour, for testing moves, frame data and blocking.
// Its state can be changed during the fight with the number keys (1 Idle, 2 Attack, 3 Block).
// Like every controller it only sends FighterCommands, so the fighter's normal rules still apply.
public class TrainingDummy : MonoBehaviour, IFighterController
{
    public enum State
    {
        Idle,     // stands still
        Attack,   // stands still and attacks again as soon as it can (test counter hits and punishes)
        Block,    // guards in place without walking back; crouches against lows so every attack is blocked,
                  // then attacks back after blocking (always after a blocked follow-up), then guards again
    }

    [SerializeField] private BaseFighter opponent;
    [SerializeField] private State state = State.Idle;
    [Tooltip("Number keys 1 / 2 / 3 switch the state during the fight")]
    [SerializeField] private bool keysChangeState = true;
    [Tooltip("Shows the dummy's state in the top-left corner of the Game view")]
    [SerializeField] private bool showStateLabel = true;
    [SerializeField] private int seed = 1;   // picks which attack to use when it has several
    [Header("Block state: attacking back")]
    [Tooltip("Chance to attack back when blockstun ends after blocking an attack (0 = only blocks)")]
    [SerializeField, Range(0f, 1f)] private float counterChance = 0.5f;
    [Tooltip("The same after blocking a follow-up, which is very unsafe on block")]
    [SerializeField, Range(0f, 1f)] private float counterAfterFollowUpChance = 1f;
    [Tooltip("Ticks to get the counter attack out (walking in when out of reach) before guarding again")]
    [SerializeField, Min(1)] private int counterWindowTicks = 12;

    private System.Random rng;

    // Block state: after a blocked attack, a counter attack (same logic as rl/fightsim/controllers.py TrainingDummy)
    private bool blocked, blockedFollowUp, blockedLow;
    private int counterTicks;        // > 0: counter-attacking
    private int counterSerial = -1;  // own AttackSerial when the counter started (one counter attack)

    public State CurrentState => state;

    private void Awake() => rng = new System.Random(seed);

    // MatchSetup calls this right after adding the component
    public void Init(BaseFighter opponentFighter, State startState = State.Idle)
    {
        opponent = opponentFighter;
        state = startState;
        rng = new System.Random(seed);
        ClearCounter();
    }

    public void SetState(State newState)
    {
        state = newState;
        ClearCounter();
    }

    private void ClearCounter()
    {
        blocked = blockedFollowUp = blockedLow = false;
        counterTicks = 0;
        counterSerial = -1;
    }

    private void Update()
    {
        if (!keysChangeState || Keyboard.current == null) return;
        if (Keyboard.current.digit1Key.wasPressedThisFrame) SetState(State.Idle);
        if (Keyboard.current.digit2Key.wasPressedThisFrame) SetState(State.Attack);
        if (Keyboard.current.digit3Key.wasPressedThisFrame) SetState(State.Block);
    }

    public FighterCommand GetCommand(BaseFighter self)
    {
        FighterCommand cmd = FighterCommand.None;
        switch (state)
        {
            case State.Attack:
                // Ask every tick; the fighter only starts one when it's free, so attacks come out back to back
                if (self is Fighter f && f.AttackCount > 0) cmd.attack = rng.Next(f.AttackCount);
                else cmd.attack = 0;
                cmd.followUp = true;   // and always finish with the follow-up when a hit allows it
                break;

            case State.Block:
                cmd = Block(self);
                break;
        }
        return cmd;
    }

    // Guard in place (no walking back) and crouch against lows, so everything gets blocked. When blockstun from a
    // blocked attack ends, attack back (counterChance, or counterAfterFollowUpChance after a blocked follow-up): the
    // first attack that reaches (the low one after blocking low), walking in when out of reach, and the follow-up when
    // it hits. Then guard again.
    private FighterCommand Block(BaseFighter self)
    {
        FighterCommand cmd = FighterCommand.None;
        Fighter me = self as Fighter;
        Fighter opp = opponent as Fighter;
        if (me == null || opp == null)
        {
            cmd.guard = true;
            cmd.crouch = OpponentAttackIsLow();
            return cmd;
        }

        if (me.IsBlockstun)
        {
            if (!blocked)
            {
                blocked = true;
                blockedFollowUp = blockedLow = false;
            }
            blockedFollowUp |= opp.IsFollowUp;
            blockedLow |= OpponentAttackIsLow();
            counterTicks = 0;
        }
        else if (blocked && me.CanAct)
        {
            blocked = false;
            float chance = blockedFollowUp ? counterAfterFollowUpChance : counterChance;
            if (rng.NextDouble() < chance)
            {
                counterTicks = counterWindowTicks;
                counterSerial = me.AttackSerial;
            }
        }
        if (me.IsHitstun || me.IsKnockedDown) counterTicks = 0;

        if (counterTicks > 0)
        {
            if (me.AttackSerial != counterSerial)   // the counter attack came out (no second one)
            {
                if (me.FollowUpAvailable && !me.FollowUpAfterBlock)
                {
                    cmd.followUp = true;   // it hit: finish with the follow-up
                    return cmd;
                }
                if (me.IsAttacking) return cmd;
                counterTicks = 0;          // done: guard again
            }
            else
            {
                counterTicks--;
                bool low = blockedLow;
                if (me.AttackWouldReach(0, low)) { cmd.attack = 0; cmd.crouch = low; }
                else if (me.AttackWouldReach(0, !low)) { cmd.attack = 0; cmd.crouch = !low; }
                else cmd.moveX = opp.transform.position.x >= me.transform.position.x ? 1f : -1f;   // walk in
                return cmd;
            }
        }

        cmd.guard = true;
        cmd.crouch = OpponentAttackIsLow();
        return cmd;
    }

    private bool OpponentAttackIsLow() =>
        opponent is Fighter f && f.CurrentAttack != null && f.CurrentAttack.height == AttackHeight.Low;

    private void OnGUI()
    {
        if (!showStateLabel) return;
        string keys = keysChangeState ? "   (1 Idle  2 Attack  3 Block)" : "";
        GUI.Label(new Rect(10, 10, 500, 25), "Dummy: " + state + keys);
    }
}
