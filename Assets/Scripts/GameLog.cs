using UnityEngine;

// One switch for the game's chatty Console messages (every hit, block, health change, round result).
// They help while testing, but during RL training thousands of fights run at high speed and the logging
// alone would slow everything down. TrainingStepper turns it off automatically when a trainer is connected.
// Warnings and errors still use Debug.LogWarning / Debug.LogError directly and are never silenced.
public static class GameLog
{
    public static bool Enabled = true;

    public static void Info(string message)
    {
        if (Enabled) Debug.Log(message);
    }
}
