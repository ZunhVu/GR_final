using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using UnityEngine;

// The replay that is about to be (or is being) watched, carried from the Replays page into the fight scene.
// A static class keeps its values when a new scene loads, like MatchSettings.
//
// How a replay works: the match logs (MatchRecorder) hold the rules, both characters, their start positions and
// every input of both sides, stamped with the tick. The game is deterministic, so MatchSetup spawns the same
// characters, ReplayController feeds the recorded inputs back in tick by tick, and the same match plays again.
public static class ReplaySession
{
    public static MatchRecorder.MatchLog Log { get; private set; }
    public static string LogPath { get; private set; }
    public static CharacterData P1 { get; private set; }
    public static CharacterData P2 { get; private set; }

    // True while a replay is picked: MatchSetup builds a replay instead of a normal match
    public static bool IsActive => Log != null && P1 != null && P2 != null;

    // Set when leaving a replay: the main menu opens the Replays page again instead of its first page
    public static bool ReturnToReplays { get; set; }

    public static void Begin(string path, MatchRecorder.MatchLog log, CharacterData p1, CharacterData p2)
    {
        LogPath = path;
        Log = log;
        P1 = p1;
        P2 = p2;
    }

    public static void Clear()
    {
        Log = null;
        LogPath = null;
        P1 = P2 = null;
    }

    // ---------- reading logs ----------

    // Reads a match log. Null (and a warning) if the file can't be read or isn't a match log.
    public static MatchRecorder.MatchLog Load(string path)
    {
        try
        {
            MatchRecorder.MatchLog log = JsonUtility.FromJson<MatchRecorder.MatchLog>(File.ReadAllText(path));
            if (log == null || log.players == null || log.players.Length < 2 || log.inputs == null) return null;
            return log;
        }
        catch (Exception e)
        {
            Debug.LogWarning("Replay: couldn't read " + Path.GetFileName(path) + ": " + e.Message);
            return null;
        }
    }

    // The character a log names (its CharacterData asset name), or null if the roster doesn't have it
    public static CharacterData FindCharacter(CharacterRoster roster, string assetName)
    {
        if (roster == null || string.IsNullOrEmpty(assetName)) return null;
        foreach (CharacterData c in roster.characters)
            if (c != null && c.name == assetName) return c;
        return null;
    }

    // True if the character's gameplay numbers are the ones the log was recorded with (otherwise the replay may differ)
    public static bool SameNumbers(MatchRecorder.PlayerInfo info, CharacterData c) =>
        c != null && (string.IsNullOrEmpty(info.dataHash) || info.dataHash == MatchRecorder.DataHash(c));

    // A log's start time, for sorting newest first (DateTime.MinValue if it can't be read)
    public static DateTime Date(MatchRecorder.MatchLog log) =>
        DateTime.TryParseExact(log.date, "yyyy-MM-dd HH:mm:ss", CultureInfo.InvariantCulture, DateTimeStyles.None, out DateTime d)
            ? d : DateTime.MinValue;

    // "PlayerController" → "Player", "NeuralOpponent (PPO, fighter_ppo)" → "PPO agent", ...
    public static string ControllerName(string controller)
    {
        if (string.IsNullOrEmpty(controller)) return "?";
        if (controller.StartsWith("PlayerController")) return "Player";
        if (controller.StartsWith("ScriptedCPU")) return "Scripted CPU";
        if (controller.StartsWith("TrainingDummy")) return "Dummy";
        if (controller.StartsWith("NeuralOpponent"))
            return controller.Contains("PPO") ? "PPO agent" : controller.Contains("DQN") ? "DQN agent" : "RL agent";
        return controller;
    }

    // "P1 WINS 2 - 1", "DRAW 2 - 2", "Unfinished (quit)"
    public static string ResultText(MatchRecorder.MatchLog log)
    {
        string score = log.roundWins != null && log.roundWins.Length >= 2 ? log.roundWins[0] + " - " + log.roundWins[1] : "";
        if (!log.finished) return "Unfinished (" + (string.IsNullOrEmpty(log.endedBy) ? "?" : log.endedBy) + ") " + score;
        return (string.IsNullOrEmpty(log.result) ? "Over" : log.result) + " " + score;
    }
}

// Plays one side of a recorded match: every tick it returns the command the log has for that side.
// The log only has a line when a side's command changed, so the last one stays until the next line.
public class ReplayController : IFighterController
{
    private readonly RoundManager clock;
    private readonly List<int> ticks = new List<int>();
    private readonly List<FighterCommand> commands = new List<FighterCommand>();
    private int next;
    private FighterCommand current = FighterCommand.None;

    // inputs: the log's lines "tick,side,moveX,attack,crouch,guard,followUp"; side: 0 = P1, 1 = P2
    public ReplayController(List<string> inputs, int side, RoundManager roundManager)
    {
        clock = roundManager;
        foreach (string line in inputs)
        {
            string[] p = line.Split(',');
            if (p.Length < 7 || Int(p[1]) != side) continue;
            ticks.Add(Int(p[0]));
            commands.Add(new FighterCommand
            {
                moveX = Int(p[2]),
                attack = Int(p[3]),
                crouch = p[4] == "1",
                guard = p[5] == "1",
                followUp = p[6] == "1",
            });
        }
    }

    public FighterCommand GetCommand(BaseFighter self)
    {
        int now = clock != null ? clock.MatchTick : 0;
        while (next < ticks.Count && ticks[next] <= now) current = commands[next++];
        return current;
    }

    private static int Int(string s) => int.Parse(s.Trim(), CultureInfo.InvariantCulture);
}
