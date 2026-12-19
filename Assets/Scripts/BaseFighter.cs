using System.Collections.Generic;
using UnityEngine;

public abstract class BaseFighter : MonoBehaviour
{
    [Header("facing")]
    [SerializeField] protected BaseFighter opponent;
    [SerializeField] private float facingDeadzone = 0.05f;
    [SerializeField] protected bool facingRight = true;

    [Header("stage")]
    [SerializeField] protected Collider2D leftWall;
    [SerializeField] protected Collider2D rightWall;

    [Header("hurtbox (sprite units, before scale, facing right)")]
    [SerializeField] protected Vector2 hurtboxOffset = new Vector2(0f, 0.155f);
    [SerializeField] protected Vector2 hurtboxSize = new Vector2(0.15f, 0.31f);
    private Health health;
    private int stunTicks;
    private bool stunStartedThisTick;   // so a stun of N ticks lasts N full ticks after the hit

    private float pushPerTick;//distanced mover when pushed
    private int pushTicksLeft;

    // Found on first use, so it doesn't depend on Awake order
    public Health FighterHealth => health != null ? health : (health = GetComponent<Health>());
    public bool IsKO => FighterHealth != null && FighterHealth.IsKO;
    public bool FacingRight => facingRight;
    public BaseFighter Opponent => opponent;

    // Set by RoundManager before a round starts and after it ends: the controller's commands are ignored
    // (the fighter stands still), but attacks and stun already running still finish.
    public bool InputLocked { get; set; }

    // The RoundManager that steps this fighter (set when its match starts). Null = the fighter steps itself.
    public RoundManager Driver { get; set; }

    // Set by MatchSetup when the fighters are spawned
    public void SetOpponent(BaseFighter other) => opponent = other;
    public void SetStage(Collider2D left, Collider2D right)
    {
        leftWall = left;
        rightWall = right;
    }

    // The fighter's exact position, used by all gameplay (hitboxes, distances, walls, pushback, the AIs and the
    // agents' observations). The physics body only follows it for display: Rigidbody2D keeps its centre of mass,
    // not its position, so a position read back from physics can be off by a float32 step (1e-7), and an attack
    // at exactly its maximum reach could then miss. The Python simulator keeps the same exact value.
    private Vector2 position;
    private bool positionSet;
    public Vector2 Position => positionSet ? position : (Vector2)transform.position;   // before Awake: the Transform

    // Puts the fighter at p: the exact position, the Transform and (in Fighter) the physics body
    protected virtual void PlaceAt(Vector2 p)
    {
        position = p;
        positionSet = true;
        transform.position = new Vector3(p.x, p.y, transform.position.z);
    }

    // The area that can be hit, in world space. Hits are rectangle overlaps, so no colliders are needed.
    public virtual Rect Hurtbox => LocalBoxToWorld(hurtboxOffset, hurtboxSize);

    // Would this hitbox touch any part of this fighter that can be hit? Every hit check goes through here,
    // so a fighter with extra hurtboxes (e.g. an extended sword arm) overrides this to include them.
    // A knocked-down fighter can't be hit at all.
    public virtual bool IsHitBy(Rect hitbox) => !IsKnockedDown && hitbox.Overlaps(Hurtbox);

    // Turns a box measured on the sprite (facing right, before scale) into world space.
    // The fighter's scale is negative on x when facing left, which mirrors the offset automatically.
    protected Rect LocalBoxToWorld(Vector2 offset, Vector2 size)
    {
        Vector3 s = transform.lossyScale;
        Vector2 center = Position + new Vector2(offset.x * s.x, offset.y * s.y);
        Vector2 worldSize = new Vector2(Mathf.Abs(size.x * s.x), Mathf.Abs(size.y * s.y));
        return new Rect(center - worldSize / 2f, worldSize);
    }

    //stun
    public bool IsHitstun { get; private set; }
    public bool IsBlockstun { get; private set; }
    public bool IsStunned => IsHitstun || IsBlockstun;
    public int StunTicksLeft => IsKnockedDown ? knockdownTicks : IsStunned ? stunTicks : 0;

    //knockdown: falls, lies down, gets up. Can't act and can't be hit for the whole time.
    [Header("knockdown (ticks; a Fighter takes these from its CharacterData)")]
    [SerializeField] protected int knockdownFallTicks = 20;
    [SerializeField] protected int knockdownDownTicks = 20;     // default lying time; an attack can set its own
    [SerializeField] protected int knockdownGetUpTicks = 18;
    private int knockdownTicks;                 // ticks left until standing and free again
    private bool knockdownStartedThisTick;
    private int downTicks;                      // lying time of the current knockdown (set by the attack)
    public enum KnockdownPhase { None, Fall, Down, GetUp }
    public bool IsKnockedDown => knockdownTicks > 0;
    public int KnockdownTicksLeft => knockdownTicks;
    // Length of the current knockdown (or of a default one when not knocked down)
    public int KnockdownTotalTicks => knockdownFallTicks + (IsKnockedDown ? downTicks : knockdownDownTicks) + knockdownGetUpTicks;
    public KnockdownPhase CurrentKnockdownPhase
    {
        get
        {
            if (!IsKnockedDown) return KnockdownPhase.None;
            if (knockdownTicks <= knockdownGetUpTicks) return KnockdownPhase.GetUp;
            if (knockdownTicks <= knockdownGetUpTicks + downTicks) return KnockdownPhase.Down;
            return KnockdownPhase.Fall;
        }
    }
    // Free to walk, block and attack: not in hitstun, blockstun or knockdown
    public bool CanAct => !IsStunned && !IsKnockedDown;

    // Ticks until this fighter's current action is over and it can act again (0 when free).
    // Used for the frame advantage log; a Fighter reports what's left of its attack.
    public virtual int RecoveryTicksLeft => 0;

    // The command this fighter used on the current tick (after InputLocked). The match recorder saves it.
    public virtual FighterCommand LastCommand => FighterCommand.None;

    //FILL IT YOURSELF
    //Each fighter script resets its own position, facing, state, and so on here.
    protected abstract void OnResetFighter();
    protected abstract bool WantsToBlock { get; }
    protected virtual bool AllowBlock => true;
    // Can the current posture block this attack's height? (Fighter: lows need a crouching block)
    protected virtual bool CanBlock(AttackData atk) => true;
    public virtual bool IsCrouching => false;
    protected virtual void OnInterrupted() { }
    public enum AttackPhase {None, Startup,Active,Recovery}
    public enum HitType { None, Blocked, Normal, Counter, PunishCounter}
    public virtual AttackPhase CurrentAttackPhase => AttackPhase.None;
    public event System.Action<HitType, AttackData> HitReceived;

    // A hit found this tick but not applied yet, so every fighter's hits come from the same moment
    public struct PendingHit
    {
        public BaseFighter target;
        public BaseFighter attacker;
        public AttackData attack;
        public float attackerX;
    }

    // One tick is split into phases. RoundManager runs each phase for every fighter before the next phase,
    // so two attacks landing on the same tick both hit (a trade) instead of whoever updates first winning.
    public virtual void ReadCommand() { }                          // 1. ask the controller what to do
    public virtual void Advance() { }                              // 2. start / advance attacks
    public virtual void CollectHits(List<PendingHit> hits) { }     // 3. add the hits this fighter lands
    public virtual void Move() { }                                 // 5. stun countdown, facing, movement (only planned)
                                                                   // (4. all hits are applied in between)
                                                                   // 6. bodies are separated (RoundManager.SeparateBodies)
    public virtual void CommitMove() { }                           // 7. apply the planned position

    // Body collision: Move() doesn't move the fighter yet, it plans the new x. RoundManager then pushes
    // overlapping bodies apart, and CommitMove() applies the result.
    public float PlannedX { get; protected set; }   // where this fighter will be at the end of the tick
    public float LastX { get; protected set; }      // where it was before this tick's move

    // Moves the planned position (used when bodies push each other), never through a wall
    public void ShiftPlanned(float dx) => PlannedX = ClampToStage(PlannedX + dx, BodyHalfWidth);

    private readonly List<PendingHit> soloHits = new List<PendingHit>();

    // Fallback for scenes without a RoundManager driving this fighter: run the phases for this fighter alone
    protected virtual void FixedUpdate()
    {
        if (RoundManager.Drives(this)) return;
        ReadCommand();
        Advance();
        soloHits.Clear();
        CollectHits(soloHits);
        foreach (PendingHit h in soloHits) h.target.ReceiveHit(h.attack, h.attackerX, h.attacker);   // solo: no advantage log
        Move();
        CommitMove();
    }

    //Got hit
    // attacker is optional: when given, pushback goes to the attacker instead if this fighter is already cornered
    public HitType ReceiveHit(AttackData atk, float attackerX, BaseFighter attacker = null)
    {
        if (IsKO || IsKnockedDown) return HitType.None;

        AttackPhase phase = CurrentAttackPhase;
        bool blocked = !IsHitstun && AllowBlock && WantsToBlock && CanBlock(atk);
        float pushDir = Position.x >= attackerX ? 1f : -1f;//push direction
        HitType type;
        if (blocked)
        {
            type= HitType.Blocked;
            if (atk.chipDamage > 0 && FighterHealth != null)
                FighterHealth.TakeDamage(atk.chipDamage);
            IsHitstun = false;
            IsBlockstun = true;
            stunTicks = atk.blockStunTicks;
            stunStartedThisTick = true;
            ApplyPushback(pushDir, atk.blockPushback, atk.blockStunTicks, attacker);
            GameLog.Info(name + " Blocked " + atk.name);
        }
        else
        {
            int damage = atk.damage;
            int stun = atk.hitStunTicks;

            if (phase ==AttackPhase.Startup ||phase==AttackPhase.Active)
            {
                type = HitType.Counter;
                damage = Mathf.RoundToInt(damage * SafeMult(atk.counterDamageMultiplier));
                stun += atk.counterHitBonusStun;
            }
            else if (phase==AttackPhase.Recovery)
            {
                type = HitType.PunishCounter;
                damage = Mathf.RoundToInt(damage * SafeMult(atk.punishDamageMultiplier));
                stun += atk.punishCounterBonusStun;
            }
            else
            {
                type = HitType.Normal;
            }
            if (FighterHealth != null) FighterHealth.TakeDamage(damage);
            IsHitstun = true;
            IsBlockstun = false;
            stunTicks = stun;
            stunStartedThisTick = true;
            ApplyPushback(pushDir, atk.hitPushback, atk.hitStunTicks, attacker);
            if (atk.knockdown) StartKnockdown(atk);
        }
        GameLog.Info(name + " " + type + " by " + atk.name);
        OnInterrupted();
        HitReceived?.Invoke(type, atk);
        if (attacker != null && attacker != this) attacker.OnHitLanded(type, atk);
        return type;
    }

    // Called on the attacker after its attack reached the opponent (blocked or not). Fighter uses it to open the follow-up window.
    protected virtual void OnHitLanded(HitType type, AttackData atk) { }

    // Replaces the hitstun: the fighter falls, lies down and gets up, and can't act or be hit until it's over
    private void StartKnockdown(AttackData atk)
    {
        IsHitstun = false;
        IsBlockstun = false;
        stunTicks = 0;
        downTicks = atk.knockdownDownTicks > 0 ? atk.knockdownDownTicks : knockdownDownTicks;   // the attack decides how long it lies
        knockdownTicks = Mathf.Max(1, knockdownFallTicks + downTicks + knockdownGetUpTicks);
        knockdownStartedThisTick = true;   // like stun: counting starts next tick
    }
    private static float SafeMult(float m) => m > 0f ? m : 1f;

    [Header("debug")]
    [SerializeField] private AttackData debugHit;
    //Right-click the component (or its ⋮ menu) in Play mode. Hold back while clicking to test blockstun.
    [ContextMenu("Debug: Receive Hit")]
    private void DebugReceiveHit()
    {
        if (debugHit == null || !debugHit.isValid) { Debug.LogWarning(name + ": fill in Debug Hit first"); return; }
        ReceiveHit(debugHit, Position.x + (facingRight ? 1f : -1f));
    }

    protected void TickStun()
    {
        if (IsKnockedDown)
        {
            if (knockdownStartedThisTick) knockdownStartedThisTick = false;
            else knockdownTicks--;
        }
        if (!IsStunned) return;
        if (stunStartedThisTick)
        {
            stunStartedThisTick = false;   // the hit landed this tick, counting starts next tick
            return;
        }
        stunTicks--;
        if (stunTicks <= 0)
        {
            IsHitstun = false;
            IsBlockstun = false;
        }
    }

    // Pushes this fighter away from the hit, or, if it's already against the wall it would be pushed into,
    // pushes the attacker back instead (the cornered fighter can't move, so the attacker gives the space)
    private void ApplyPushback(float dir, float distance, int ticks, BaseFighter attacker)
    {
        if (attacker != null && attacker != this && IsAgainstWall(dir))
            attacker.StartPush(-dir, distance, ticks);
        else
            StartPush(dir, distance, ticks);
    }

    // The x range the fighter's centre can be in (between the walls). False if the walls aren't set.
    public bool TryGetStage(out float minX, out float maxX)
    {
        minX = maxX = 0f;
        if (leftWall == null || rightWall == null) return false;
        minX = leftWall.bounds.max.x + BodyHalfWidth;
        maxX = rightWall.bounds.min.x - BodyHalfWidth;
        return true;
    }

    // True if this fighter is touching the wall on the given side (+1 = right wall, -1 = left wall)
    public bool IsAgainstWall(float dir)
    {
        if (leftWall == null || rightWall == null) return false;
        float x = Position.x;
        float half = BodyHalfWidth;
        const float touching = 0.001f;   // allow for rounding
        if (dir > 0f) return x >= rightWall.bounds.min.x - half - touching;
        return x <= leftWall.bounds.max.x + half + touching;
    }

    // Half the body's width: keeps the body inside the walls and stops fighters walking through each other.
    // From the box collider's size and the scale, not collider.bounds: the physics engine recomputes the bounds from
    // the body's position, so their width can be off by a float32 step (1e-7), which moved both fighters slightly
    // when they pushed each other. The Python simulator uses the same size × scale / 2.
    private Collider2D body;
    public float BodyHalfWidth
    {
        get
        {
            if (body == null) body = GetComponent<Collider2D>();
            if (body is BoxCollider2D box) return box.size.x * Mathf.Abs(transform.lossyScale.x) / 2f;
            return body != null ? body.bounds.extents.x : 0f;
        }
    }

    private void StartPush(float dir, float distance, int ticks)
    {
        pushTicksLeft = Mathf.Max(1, ticks);
        pushPerTick = dir * distance / pushTicksLeft;
    }

    protected float ConsumePush()
    {
        if (pushTicksLeft <= 0) return 0f;
        pushTicksLeft--;
        return pushPerTick;
    }

    protected float ClampToStage(float x, float halfWidth)
    {
        if (leftWall == null || rightWall == null) return x;
        float minX = leftWall.bounds.max.x + halfWidth;
        float maxX = rightWall.bounds.min.x - halfWidth;
        return Mathf.Clamp(x, minX, maxX);
    }
    public void ResetFighter()
    {
        IsHitstun = false;
        IsBlockstun = false;
        stunTicks = 0;
        stunStartedThisTick = false;
        knockdownTicks = 0;
        knockdownStartedThisTick = false;
        downTicks = 0;
        pushTicksLeft=0;
        pushPerTick = 0f;
        OnResetFighter();
        if (FighterHealth != null) FighterHealth.ResetHealth();
    }

    

    public void SetFacing(bool right)
    {
        facingRight = right;
        Vector3 s = transform.localScale;
        s.x = Mathf.Abs(s.x) * (right ? 1f : -1f);
        transform.localScale = s;
    }
    protected void UpdateFacing()
    {
        if (opponent == null) return;
        float dx = opponent.Position.x - Position.x;
        if (Mathf.Abs(dx) < facingDeadzone) return;
        bool shouldFaceRight = dx > 0f;
        if (shouldFaceRight != facingRight)
            SetFacing(shouldFaceRight);
    }
    protected bool IsHoldingBack(float inputX)
    {
        if (Mathf.Abs(inputX) <= 0.1f) return false;
        return (inputX > 0f) != facingRight;
    }
}