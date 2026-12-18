using System;
using System.Collections.Generic;
using TMPro;
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.InputSystem.Utilities;
using UnityEngine.UI;

/// <summary>
/// The controls layout on the controls page: Right, Left, Crouch and Light Attack, each shown in a key box: an Image
/// with a Button component and a TMP text child that shows the key.
///   - The boxes are locked until the player presses Change Layout.
///   - Then clicking a box (or selecting it and pressing Enter) waits for a key ("..."); Escape cancels that one change.
///   - Save keeps the new keys (saved, also after the game is closed); Reset fills in the defaults (kept only on Save).
///   - The page's Back button (MainMenu) cancels: while changing the layout it throws the changes away and stays on
///     the page (CancelEditing); otherwise it returns to the main menu. Escape does the same.
///   - Picking a key another action already has swaps them: that action gets this one's old key (or no key, if this
///     one had none). Save is refused while an action has no key. Escape (pause) and R (restart round) can't be used.
/// The note text explains the moves that have no key of their own (block = back, crouch block = crouch + back,
/// follow-up = forward + attack) with the current keys filled in, and lists the default keys.
/// Setup: put it on the controls page (or anything under it), drag in the PlayerInput Input Actions asset, the four
/// key boxes and the buttons. Reset, the note and the status text are optional.
/// </summary>
public class ControlsMenu : MonoBehaviour
{
    [Tooltip("Assets/Input Systems/PlayerInput (the same asset MatchSetup uses)")]
    [SerializeField] private InputActionAsset actions;

    [Header("key boxes (an Image with a Button, and a TMP text child showing the key)")]
    [SerializeField] private Button rightBox;
    [SerializeField] private Button leftBox;
    [SerializeField] private Button crouchBox;
    [SerializeField] private Button lightAttackBox;

    [Header("buttons")]
    [SerializeField] private Button changeLayoutButton;
    [SerializeField] private Button saveButton;
    [SerializeField] private Button resetButton;

    [Header("texts (optional)")]
    [Tooltip("Filled in by the script: how to block, crouch block and follow up, with the current keys")]
    [SerializeField] private TMP_Text noteText;
    [Tooltip("Short messages: \"Press a key for Left\", \"J is already used for Light Attack\", \"Saved\"...")]
    [SerializeField] private TMP_Text statusText;

    private static readonly string[] ReservedKeys = { "escape", "r" };   // pause menu, restart round

    // True while waiting for a key, and for one frame after: Escape then belongs to this menu, not to Back
    public static bool BlocksEscape => capturing || Time.frameCount <= captureEndedFrame + 1;
    private static bool capturing;
    private static int captureEndedFrame = -10;

    private readonly Dictionary<KeyBindings.Slot, string> pending = new Dictionary<KeyBindings.Slot, string>();
    private readonly Dictionary<KeyBindings.Slot, Button> boxes = new Dictionary<KeyBindings.Slot, Button>();
    private readonly Dictionary<KeyBindings.Slot, TMP_Text> keyTexts = new Dictionary<KeyBindings.Slot, TMP_Text>();
    private bool editing;

    // True after Change Layout, until Save or cancel
    public bool IsEditing => editing;
    private KeyBindings.Slot captureSlot;
    private IDisposable keyListener;

    private void Awake()
    {
        boxes[KeyBindings.Slot.Right] = rightBox;
        boxes[KeyBindings.Slot.Left] = leftBox;
        boxes[KeyBindings.Slot.Crouch] = crouchBox;
        boxes[KeyBindings.Slot.LightAttack] = lightAttackBox;
        foreach (var kv in boxes)
        {
            KeyBindings.Slot slot = kv.Key;
            Button box = kv.Value;
            if (box == null) { Debug.LogWarning($"ControlsMenu: no key box for {KeyBindings.DisplayName(slot)}"); continue; }
            keyTexts[slot] = box.GetComponentInChildren<TMP_Text>(true);
            if (keyTexts[slot] == null)
                Debug.LogWarning($"ControlsMenu: the {KeyBindings.DisplayName(slot)} box has no TMP text child to show the key");
            box.onClick.AddListener(() => StartCapture(slot));
        }
        if (changeLayoutButton != null) changeLayoutButton.onClick.AddListener(() => { Click(); SetEditing(true); });
        if (saveButton != null) saveButton.onClick.AddListener(Save);
        if (resetButton != null) resetButton.onClick.AddListener(ResetToDefaults);
        if (actions == null) Debug.LogError("ControlsMenu: drag the PlayerInput Input Actions asset into Actions");
    }

    private void OnEnable()
    {
        KeyBindings.LoadSaved(actions);
        Discard();
        Status("");
    }

    private void OnDisable()
    {
        StopCapture();
        if (editing) Discard();   // leaving the page without Save throws the changes away
    }

    // ---------- edit mode ----------

    private void SetEditing(bool on)
    {
        editing = on;
        foreach (Button b in boxes.Values) if (b != null) b.interactable = on;
        if (changeLayoutButton != null) changeLayoutButton.interactable = !on;
        if (saveButton != null) saveButton.interactable = on;
        if (resetButton != null) resetButton.interactable = on;
        if (on) Status("Click a key box, then press the new key");
    }

    // The Back button while changing the layout: throw the changes away, lock the boxes, stay on the page
    public void CancelEditing()
    {
        Click();
        Discard();
        Status("Changes cancelled");
    }

    // Back to the saved keys, boxes locked
    private void Discard()
    {
        StopCapture();
        foreach (KeyBindings.Slot s in boxes.Keys) pending[s] = KeyBindings.CurrentPath(actions, s);
        SetEditing(false);
        Refresh();
    }

    private void Save()
    {
        Click();
        StopCapture();
        foreach (var kv in pending)
            if (string.IsNullOrEmpty(kv.Value))   // every action needs a key, or the fighter couldn't do it
            {
                Status($"{KeyBindings.DisplayName(kv.Key)} has no key: give it one before saving");
                return;
            }
        foreach (var kv in pending) KeyBindings.Set(actions, kv.Key, kv.Value);
        KeyBindings.Save(actions);
        SetEditing(false);
        Refresh();
        Status("Saved");
    }

    private void ResetToDefaults()
    {
        Click();
        StopCapture();
        foreach (KeyBindings.Slot s in boxes.Keys) pending[s] = KeyBindings.DefaultPath(actions, s);
        Refresh();
        Status("Default keys filled in: press Save to keep them");
    }

    // ---------- catching a key ----------

    private void StartCapture(KeyBindings.Slot slot)
    {
        // not when locked, and not from the key that was just caught (Enter / Space would click the box again)
        if (!editing || Time.frameCount <= captureEndedFrame + 1) return;
        Click();
        StopCapture();
        capturing = true;
        captureSlot = slot;
        if (keyTexts.TryGetValue(slot, out TMP_Text t) && t != null) t.text = "...";
        Status($"Press a key for {KeyBindings.DisplayName(slot)} (Escape cancels)");
        // the next keyboard key (mouse clicks are ignored)
        keyListener = InputSystem.onAnyButtonPress.Where(c => c.device is Keyboard).CallOnce(OnKey);
    }

    private void OnKey(InputControl key)
    {
        keyListener = null;
        string path = "<Keyboard>/" + key.name;
        string name = KeyBindings.KeyName(path);
        if (key.name == "escape") Status("Cancelled");
        else if (Array.IndexOf(ReservedKeys, key.name) >= 0)
            Status($"{name} can't be used (Escape = pause, R = restart round)");
        else if (UsedBy(path, captureSlot, out KeyBindings.Slot other))
        {
            // Swap: the other action gets this one's old key, or none if this one had no key
            string old = pending.TryGetValue(captureSlot, out string o) ? o : "";
            pending[captureSlot] = path;
            pending[other] = old;
            Status(string.IsNullOrEmpty(old)
                ? $"{KeyBindings.DisplayName(captureSlot)}: {name}. {KeyBindings.DisplayName(other)} has no key now"
                : $"Swapped: {KeyBindings.DisplayName(captureSlot)} {name}, " +
                  $"{KeyBindings.DisplayName(other)} {KeyBindings.KeyName(old)}");
        }
        else
        {
            pending[captureSlot] = path;
            Status($"{KeyBindings.DisplayName(captureSlot)}: {name}. Press Save to keep it");
        }
        StopCapture();
        Refresh();
    }

    private bool UsedBy(string path, KeyBindings.Slot except, out KeyBindings.Slot other)
    {
        foreach (var kv in pending)
            if (kv.Key != except && string.Equals(kv.Value, path, StringComparison.OrdinalIgnoreCase))
            {
                other = kv.Key;
                return true;
            }
        other = except;
        return false;
    }

    private void StopCapture()
    {
        keyListener?.Dispose();
        keyListener = null;
        if (capturing) captureEndedFrame = Time.frameCount;
        capturing = false;
    }

    // ---------- showing ----------

    private void Refresh()
    {
        foreach (var kv in keyTexts)
            if (kv.Value != null && pending.TryGetValue(kv.Key, out string p)) kv.Value.text = KeyBindings.KeyName(p);
        if (noteText != null)
        {
            string crouch = Key(KeyBindings.Slot.Crouch), attack = Key(KeyBindings.Slot.LightAttack);
            noteText.text =
                "Block: hold back (away from the opponent)\n" +
                $"Crouch block: {crouch} + back\n" +
                $"Low attack: {crouch} + {attack}\n" +
                $"Follow-up: forward + {attack}, right after an attack hits or is blocked\n" +
                "Default keys: " + DefaultLayout();
        }
    }

    // "Right D, Left A, Crouch S, Light Attack J" (from the Input Actions asset, so it is always right)
    private string DefaultLayout()
    {
        var parts = new List<string>();
        foreach (KeyBindings.Slot s in boxes.Keys)
            parts.Add(KeyBindings.DisplayName(s) + " " + KeyBindings.KeyName(KeyBindings.DefaultPath(actions, s)));
        return string.Join(", ", parts);
    }

    private string Key(KeyBindings.Slot s) => pending.TryGetValue(s, out string p) ? KeyBindings.KeyName(p) : "-";

    private void Status(string message)
    {
        if (statusText != null) statusText.text = message;
    }

    private static void Click() => SoundManager.Play(SoundManager.Sfx.Button);
}
