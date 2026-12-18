using UnityEngine;
using UnityEngine.InputSystem;

/// <summary>
/// The player's own keys. The defaults are in Assets/Input Systems/PlayerInput.inputactions; the player's changes are
/// "binding overrides" on top of them, saved in PlayerPrefs (so they stay after the game is closed).
///   ControlsMenu (options page) changes and saves them; PlayerController loads them before every fight.
/// Only these four can be changed: Right / Left / Crouch (parts of the "Walk" action) and Light Attack.
/// Block, crouching block and the follow-up have no keys of their own: they come from walking back / forward.
/// </summary>
public static class KeyBindings
{
    public enum Slot { Right, Left, Crouch, LightAttack }

    private const string PrefsKey = "KeyBindings";

    public static string DisplayName(Slot s) => s == Slot.LightAttack ? "Light Attack" : s.ToString();

    // The action and the index of the binding a slot changes (-1 if the asset doesn't have it)
    public static bool Find(InputActionAsset asset, Slot s, out InputAction action, out int index)
    {
        index = -1;
        action = asset != null ? asset.FindAction(s == Slot.LightAttack ? "Light Attack" : "Walk") : null;
        if (action == null) return false;
        string part = s == Slot.Right ? "right" : s == Slot.Left ? "left" : s == Slot.Crouch ? "down" : null;
        for (int i = 0; i < action.bindings.Count; i++)
        {
            InputBinding b = action.bindings[i];
            bool match = part != null
                ? b.isPartOfComposite && string.Equals(b.name, part, System.StringComparison.OrdinalIgnoreCase)
                : !b.isComposite && !b.isPartOfComposite && b.path.StartsWith("<Keyboard>");
            if (match) { index = i; return true; }
        }
        return false;
    }

    // The key a slot uses now (with the player's change, if any), as a binding path such as "<Keyboard>/d"
    public static string CurrentPath(InputActionAsset asset, Slot s) =>
        Find(asset, s, out InputAction a, out int i) ? a.bindings[i].effectivePath : "";

    // The key a slot has in the Input Actions asset, without the player's change
    public static string DefaultPath(InputActionAsset asset, Slot s) =>
        Find(asset, s, out InputAction a, out int i) ? a.bindings[i].path : "";

    public static void Set(InputActionAsset asset, Slot s, string path)
    {
        if (!Find(asset, s, out InputAction a, out int i)) return;
        if (path == a.bindings[i].path) a.RemoveBindingOverride(i);   // back to the default: no override needed
        else a.ApplyBindingOverride(i, path);
    }

    // "<Keyboard>/leftArrow" → "Left Arrow"
    public static string KeyName(string path) =>
        string.IsNullOrEmpty(path) ? "-"
            : InputControlPath.ToHumanReadableString(path, InputControlPath.HumanReadableStringOptions.OmitDevice);

    // Puts the saved keys on the asset (or the defaults if nothing was saved)
    public static void LoadSaved(InputActionAsset asset)
    {
        if (asset == null) return;
        asset.RemoveAllBindingOverrides();
        string json = PlayerPrefs.GetString(PrefsKey, "");
        if (!string.IsNullOrEmpty(json)) asset.LoadBindingOverridesFromJson(json);
    }

    public static void Save(InputActionAsset asset)
    {
        if (asset == null) return;
        PlayerPrefs.SetString(PrefsKey, asset.SaveBindingOverridesAsJson());
        PlayerPrefs.Save();
    }
}
