using System;

/// <summary>
/// Seeds for the AI's random choices (ScriptedCPU, the PPO agent's sampling), taken from the clock so every match plays
/// differently. Two seeds asked for at the same moment (P1 and P2 set up in the same frame) still differ, so two CPUs
/// never draw the same numbers. The seed used is saved in the match log, so a match can still be told apart / repeated.
/// </summary>
public static class RandomSeed
{
    private static int counter;

    public static int FromClock()
    {
        unchecked
        {
            long t = DateTime.Now.Ticks;
            int s = (int)t ^ (int)(t >> 32) ^ (++counter * (int)0x9E3779B9);
            return s & int.MaxValue;   // System.Random wants a non-negative seed
        }
    }
}
