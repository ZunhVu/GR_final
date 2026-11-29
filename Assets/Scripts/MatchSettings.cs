// The two ways to play, picked on the main menu
public enum GameMode
{
    Training = 0,   // against the TrainingDummy (Idle / Attack / Block with 1 / 2 / 3): no timer, no rounds, health refills
    Versus = 1,     // each side played by MatchSettings.p1Controller / p2Controller: 100 s rounds, first to 2, Retry / Quit, match logs
}

// Who controls a side in Versus, picked on the character select screen. At most one side can be the Player
// (there is one keyboard); with none, the two AIs play each other.
public enum ControllerType
{
    Player = 0,        // keyboard / gamepad (PlayerController)
    ScriptedCPU = 1,   // the rule-based ScriptedCPU
    PPO = 2,           // the PPO network trained in rl/ (NeuralOpponent, Models/fighter_ppo)
    DQN = 3,           // the DQN network trained in rl/ (NeuralOpponent, Models/fighter_dqn)
}

// What the menus picked, carried over into the fight scene.
// A static class keeps its values when a new scene loads. The picks are empty (null) when the fight scene is played directly.
public static class MatchSettings
{
    public static GameMode mode = GameMode.Versus;
    public static CharacterData p1;
    public static CharacterData p2;
    // Versus: who controls each side (kept between matches)
    public static ControllerType p1Controller = ControllerType.Player;
    public static ControllerType p2Controller = ControllerType.ScriptedCPU;

    public static string Describe(ControllerType t) =>
        t == ControllerType.Player ? "Player" : t == ControllerType.PPO ? "PPO agent"
        : t == ControllerType.DQN ? "DQN agent" : "Scripted CPU";

    // The next choice for a side, skipping Player when the other side is already the Player
    public static ControllerType Next(ControllerType current, ControllerType otherSide)
    {
        ControllerType next = current;
        for (int i = 0; i < 4; i++)
        {
            next = (ControllerType)(((int)next + 1) % 4);
            if (next != ControllerType.Player || otherSide != ControllerType.Player) return next;
        }
        return current;
    }

    public static bool HasPicks => p1 != null && p2 != null;

    // Forget the characters (the mode stays, it was just chosen on the main menu)
    public static void ClearPicks()
    {
        p1 = null;
        p2 = null;
    }
}
