using UnityEngine;

// One switch for the game's chatty Console messages (every hit, block, health change, round result).
// Off by default, so the editor Console and the build's Player.log stay quiet; set Enabled = true while testing
// to see every hit again. Warnings and errors still use Debug.LogWarning / Debug.LogError directly and are never silenced.
public static class GameLog
{
    public static bool Enabled = false;

    public static void Info(string message)
    {
        if (Enabled) Debug.Log(message);
    }
}
