using UnityEngine;
using UnityEngine.InputSystem;

// Turns keyboard/gamepad input (the "Walk" and "Light Attack" actions) into fighter commands.
// ("Heavy Attack", on K, is in the Input Actions asset but not used yet.)
// MatchSetup adds it to the human player's fighter and calls Init with the project's Input Actions asset.
// Attack alone = the normal attack (the crouching one while holding down). Forward + attack = the follow-up when it is
// available (right after a Stab / Low Stab hit or was blocked); otherwise it is the normal attack too. So after an
// attack connects, the player can choose another normal attack or the follow-up, like the RL agents and the CPU.
public class PlayerController : MonoBehaviour, IFighterController
{
    [Tooltip("Only needed for a fighter placed by hand; MatchSetup passes it in through Init")]
    [SerializeField] private InputActionAsset actions;

    [Tooltip("How many ticks a press is remembered. Pressing a little early (during stun or recovery) " +
             "still comes out on the first tick the fighter can act.")]
    [SerializeField, Min(1)] private int bufferTicks = 6;

    private InputAction moveAction;
    private InputAction attackAction;
    private bool attackPressed;    // set by the input event, picked up on the next tick
    private int bufferLeft;        // ticks the latest press is still valid for
    private int serialAtPress;     // the fighter's AttackSerial when pressed, to see when the attack came out
    private bool followUpAtPress;  // forward (toward the opponent, not crouching) was held when attack was pressed

    private void Awake()
    {
        if (actions != null) Init(actions);
    }

    public void Init(InputActionAsset inputActions)
    {
        Unhook();
        actions = inputActions;
        KeyBindings.LoadSaved(actions);   // the player's own keys from the options page, if any
        moveAction = actions.FindAction("Walk", true);
        attackAction = actions.FindAction("Light Attack", true);   // must match the action name in PlayerInput.inputactions
        moveAction.Enable();
        attackAction.Enable();
        if (isActiveAndEnabled) Hook();
    }

    private void OnEnable() => Hook();

    private void OnDisable()
    {
        Unhook();
        attackPressed = false;
        bufferLeft = 0;
        followUpAtPress = false;
    }

    private void Hook()
    {
        Unhook();   // never subscribe twice
        if (attackAction != null) attackAction.performed += OnAttackPerformed;
    }

    private void Unhook()
    {
        if (attackAction != null) attackAction.performed -= OnAttackPerformed;
    }

    // A press while the game is paused (pause menu) is ignored, so it can't come out as an attack on Continue
    private void OnAttackPerformed(InputAction.CallbackContext ctx)
    {
        if (Time.timeScale > 0f) attackPressed = true;
    }

    public FighterCommand GetCommand(BaseFighter self)
    {
        FighterCommand cmd = FighterCommand.None;
        if (moveAction != null)
        {
            Vector2 walk = moveAction.ReadValue<Vector2>();
            cmd.moveX = walk.x;
            cmd.crouch = walk.y < -0.5f;   // holding down (S) = crouch; down-back = crouching block
        }

        int serial = self is Fighter f ? f.AttackSerial : 0;
        if (attackPressed)
        {
            attackPressed = false;
            bufferLeft = bufferTicks;
            serialAtPress = serial;
            // Read at the press and kept for the whole buffer. Forward = the way the fighter faces (as for blocking,
            // where back = away from it); down-forward is the crouching attack, not the follow-up.
            followUpAtPress = IsHoldingForward(self, cmd.moveX) && !cmd.crouch;
        }
        else if (serial != serialAtPress)
        {
            bufferLeft = 0;   // the buffered attack came out, so one press gives one attack
        }

        if (bufferLeft > 0)
        {
            cmd.attack = 0;
            cmd.followUp = followUpAtPress;   // forward + attack: the follow-up (only used when it's available)
            bufferLeft--;
        }
        return cmd;
    }

    private static bool IsHoldingForward(BaseFighter self, float inputX)
    {
        if (self == null || Mathf.Abs(inputX) <= 0.1f) return false;
        return (inputX > 0f) == self.FacingRight;
    }
}
