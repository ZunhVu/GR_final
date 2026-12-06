// The opponent's habits, measured during play: the agent's short-term memory.
// Each habit is a rate between 0 and 1 ("in situation X, how often does the opponent do Y?"), kept as a moving
// average over the recent times the situation happened, so a player who changes style is noticed within a few exchanges.
// Every rate starts at 0.5 ("don't know yet"). NeuralOpponent (and the Python env) feed it every tick and put the rates in their observations.
public class OpponentProfile
{
    public const int Count = 7;              // number of rates (observations)
    private const float Rate = 0.15f;        // weight of each new sample: about the last 6-10 times count most
    private const int OpportunityTicks = 8;  // length of one "could have attacked" sample
    private const int AfterBlockstunTicks = 10;
    private const float AttackDistance = 0.5f; // opponent closer than this (world units) counts as "in range"

    // ---- the rates ----
    public float BlockRate { get; private set; }          // our attack reached them while they were free: blocked?
    public float CrouchBlockShare { get; private set; }   // of their blocks: crouching?
    public float AttackRate { get; private set; }         // free and in range for a moment: did they attack?
    public float LowShare { get; private set; }           // of their attacks: crouching (low) ones?
    public float FollowUpAfterBlock { get; private set; } // their attack was blocked and the follow-up was possible: used it?
    public float AttackAfterBlockstun { get; private set; } // just left blockstun: attacked right away?
    public float WhiffRate { get; private set; }          // of their attacks: missed completely?

    // Appends the 7 rates to an observation list (all 0 when the profile isn't observed)
    public void Write(System.Collections.Generic.List<float> o, bool enabled)
    {
        o.Add(enabled ? BlockRate : 0f);
        o.Add(enabled ? CrouchBlockShare : 0f);
        o.Add(enabled ? AttackRate : 0f);
        o.Add(enabled ? LowShare : 0f);
        o.Add(enabled ? FollowUpAfterBlock : 0f);
        o.Add(enabled ? AttackAfterBlockstun : 0f);
        o.Add(enabled ? WhiffRate : 0f);
    }

    // ---- what is being watched ----
    private bool opponentWasFree;           // last tick: could act and wasn't attacking (so a hit on them was a real block test)
    private int lastSerial;                 // opponent's AttackSerial, to see attacks start
    private bool wasAttacking, attackConnected;
    private bool wasBlockstun;
    private int afterBlockstunLeft = -1;    // >= 0: watching for an attack after their blockstun ended
    private bool watchingFollowUp;          // their follow-up window after a block is open
    private int opportunityLeft = -1;       // >= 0: an "in range and free" sample is running
    private bool attackedInOpportunity;

    public OpponentProfile() => Reset(null);

    public void Reset(Fighter opponent)
    {
        BlockRate = CrouchBlockShare = AttackRate = LowShare = 0.5f;
        FollowUpAfterBlock = AttackAfterBlockstun = WhiffRate = 0.5f;
        opponentWasFree = false;
        lastSerial = opponent != null ? opponent.AttackSerial : 0;
        wasAttacking = attackConnected = wasBlockstun = false;
        afterBlockstunLeft = opportunityLeft = -1;
        watchingFollowUp = attackedInOpportunity = false;
    }

    // Every tick, before the hits of that tick are applied
    public void Tick(Fighter self, Fighter opponent)
    {
        if (self == null || opponent == null) return;
        bool attackStarted = opponent.AttackSerial != lastSerial;
        lastSerial = opponent.AttackSerial;

        // An attack started: low or not (the follow-up is its own thing, not counted)
        if (attackStarted && !opponent.IsFollowUp) LowShare = Mix(LowShare, opponent.IsCrouching);

        // An attack ended: did it ever touch us (hit or blocked)?
        if (wasAttacking && (!opponent.IsAttacking || attackStarted) && !attackConnected) WhiffRate = Mix(WhiffRate, true);
        else if (wasAttacking && (!opponent.IsAttacking || attackStarted)) WhiffRate = Mix(WhiffRate, false);
        if (attackStarted || !opponent.IsAttacking) attackConnected = false;
        wasAttacking = opponent.IsAttacking;

        // Free and in range: did they attack within the next few ticks?
        float distance = UnityEngine.Mathf.Abs(opponent.transform.position.x - self.transform.position.x);
        bool free = opponent.CanAct && !opponent.IsAttacking;
        if (opportunityLeft < 0 && free && distance < AttackDistance) { opportunityLeft = OpportunityTicks; attackedInOpportunity = false; }
        if (opportunityLeft >= 0)
        {
            if (attackStarted) attackedInOpportunity = true;
            if (--opportunityLeft < 0) AttackRate = Mix(AttackRate, attackedInOpportunity);
        }

        // Just left blockstun: attack within the next few ticks?
        if (wasBlockstun && !opponent.IsBlockstun) afterBlockstunLeft = AfterBlockstunTicks;
        wasBlockstun = opponent.IsBlockstun;
        if (afterBlockstunLeft >= 0)
        {
            if (attackStarted) { AttackAfterBlockstun = Mix(AttackAfterBlockstun, true); afterBlockstunLeft = -1; }
            else if (--afterBlockstunLeft < 0) AttackAfterBlockstun = Mix(AttackAfterBlockstun, false);
        }

        // Their attack was blocked by us and the follow-up became possible: did they use it?
        if (opponent.FollowUpAfterBlock) watchingFollowUp = true;
        else if (watchingFollowUp)
        {
            FollowUpAfterBlock = Mix(FollowUpAfterBlock, opponent.IsFollowUp);
            watchingFollowUp = false;
        }

        opponentWasFree = free;
    }

    // Our attack reached the opponent (their HitReceived event)
    public void OnWeHitThem(BaseFighter.HitType type, Fighter opponent)
    {
        if (!opponentWasFree) return;   // they were stunned or attacking: not a choice to block or not
        bool blocked = type == BaseFighter.HitType.Blocked;
        BlockRate = Mix(BlockRate, blocked);
        if (blocked) CrouchBlockShare = Mix(CrouchBlockShare, opponent.IsCrouching);
    }

    // Their attack reached us (our HitReceived event): it wasn't a whiff
    public void OnTheyHitUs() => attackConnected = true;

    private static float Mix(float old, bool happened) => old + Rate * ((happened ? 1f : 0f) - old);
}
