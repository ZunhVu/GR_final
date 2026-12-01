using System.Collections.Generic;
using System.IO;
using System.Text;
using Unity.InferenceEngine;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.UI;

// Checks for the trained-network opponents (NeuralOpponent). From the menu: Tools > Fighting Game > ...
// or headless:  Unity.exe -batchmode -projectPath . -executeMethod NeuralOpponentChecks.RunAllBatch -logFile log.txt
//
//   1. Model check: Unity's Inference Engine gives the same outputs as PyTorch for the observations stored by
//      rl/export_onnx.py (rl/exports/<model>.vectors.json).
//   2. Menu check: in Versus, the character select screen has a controller button per side, they cycle Player /
//      Scripted CPU / PPO / DQN, and only one side can be the Player.
//   3. Play check: full matches in the fight scene with different controllers on each side (a Player gets no input in
//      batch mode, so it stands still). Fast-forwarded; results in Logs/neural_opponent_playtest.json.
[InitializeOnLoad]
public static class NeuralOpponentChecks
{
    private const string CharacterAsset = "Assets/Data/Character/Myrmillo/Myrmillo.asset";
    private const string FightScene = "Assets/Scenes/FightingScene.unity";
    private const string SelectScene = "Assets/Scenes/CharacterSelect.unity";
    private const float TimeScale = 20f;
    private const double MatchTimeoutSeconds = 240;   // real seconds per match

    // (P1, P2) controllers of the test matches
    private static readonly ControllerType[,] Matches =
    {
        { ControllerType.Player, ControllerType.PPO },
        { ControllerType.Player, ControllerType.DQN },
        { ControllerType.ScriptedCPU, ControllerType.PPO },
        { ControllerType.ScriptedCPU, ControllerType.DQN },
        { ControllerType.PPO, ControllerType.Player },        // an AI on the left side
        { ControllerType.DQN, ControllerType.ScriptedCPU },
        { ControllerType.PPO, ControllerType.DQN },           // AI vs AI
        { ControllerType.ScriptedCPU, ControllerType.ScriptedCPU },
    };

    // play-check state. Unity can still reload scripts between matches (e.g. an asset refresh after Play mode),
    // which clears static fields, so the state is also kept in SessionState and picked up again after a reload.
    private static bool running, batch, failed;
    private static int step = -1;      // index into the match list; -1 = menu check
    private static double stepStarted;
    private static bool p1Swapped;
    private static readonly StringBuilder report = new StringBuilder();
    private static readonly List<string> results = new List<string>();
    private static int[] damageBy = new int[2];
    private static EnterPlayModeOptions savedOptions;
    private static bool savedOptionsEnabled;
    private static string sceneBefore;
    private static bool pendingStart;   // start the next step once Play mode has fully stopped

    static NeuralOpponentChecks()
    {
        EditorApplication.update += Update;
        Load();
        if (running && !pendingStart && !pendingFinish && !EditorApplication.isPlayingOrWillChangePlaymode)
            pendingStart = true;   // a reload interrupted a step: run it again
    }

    private const string Key = "NeuralOpponentChecks.";

    private static void Save()
    {
        SessionState.SetBool(Key + "running", running);
        SessionState.SetBool(Key + "batch", batch);
        SessionState.SetBool(Key + "failed", failed);
        SessionState.SetInt(Key + "step", step);
        SessionState.SetBool(Key + "pendingStart", pendingStart);
        SessionState.SetBool(Key + "pendingFinish", pendingFinish);
        SessionState.SetString(Key + "results", string.Join("␞", results));
        SessionState.SetInt(Key + "savedOptions", (int)savedOptions);
        SessionState.SetBool(Key + "savedOptionsEnabled", savedOptionsEnabled);
        SessionState.SetString(Key + "sceneBefore", sceneBefore ?? "");
    }

    private static void Load()
    {
        running = SessionState.GetBool(Key + "running", false);
        if (!running) return;
        batch = SessionState.GetBool(Key + "batch", false);
        failed = SessionState.GetBool(Key + "failed", false);
        step = SessionState.GetInt(Key + "step", -1);
        pendingStart = SessionState.GetBool(Key + "pendingStart", false);
        pendingFinish = SessionState.GetBool(Key + "pendingFinish", false);
        results.Clear();
        string r = SessionState.GetString(Key + "results", "");
        if (r.Length > 0) results.AddRange(r.Split('␞'));
        savedOptions = (EnterPlayModeOptions)SessionState.GetInt(Key + "savedOptions", 0);
        savedOptionsEnabled = SessionState.GetBool(Key + "savedOptionsEnabled", false);
        sceneBefore = SessionState.GetString(Key + "sceneBefore", "");
    }

    // ------------------------------------------------------------------ 1. model check

    [MenuItem("Tools/Fighting Game/Check Neural Opponent Models")]
    public static bool CheckModels()
    {
        bool ok = true;
        foreach (string name in new[] { "fighter_ppo", "fighter_dqn", "fighter_ppo_v1", "fighter_dqn_v1" })
        {
            var asset = Resources.Load<ModelAsset>("Models/" + name);
            string vectors = Path.Combine(Directory.GetCurrentDirectory(), "rl", "exports", name + ".vectors.json");
            if (asset == null || !File.Exists(vectors))
            {
                Log($"MODEL {name}: FAIL (model loaded: {asset != null}, vectors found: {File.Exists(vectors)})");
                ok = false;
                continue;
            }
            var data = JsonUtility.FromJson<Vectors>(WrapArrays(File.ReadAllText(vectors)));
            float maxDiff = 0f;
            int argmaxMismatch = 0;
            using var worker = new Worker(ModelLoader.Load(asset), BackendType.CPU);
            for (int i = 0; i < data.obs.Length; i++)
            {
                using var t = new Tensor<float>(new TensorShape(1, data.obs[i].v.Length), data.obs[i].v);
                worker.Schedule(t);
                float[] y = (worker.PeekOutput() as Tensor<float>).DownloadToArray();
                float[] expected = data.outputs[i].v;
                for (int k = 0; k < y.Length; k++) maxDiff = Mathf.Max(maxDiff, Mathf.Abs(y[k] - expected[k]));
                if (ArgMax(y) != ArgMax(expected)) argmaxMismatch++;
            }
            bool pass = maxDiff < 1e-3f && argmaxMismatch == 0;
            ok &= pass;
            Log($"MODEL {name}: {(pass ? "PASS" : "FAIL")} - {data.obs.Length} observations, " +
                $"max |Unity - PyTorch| = {maxDiff:E2}, argmax mismatches = {argmaxMismatch}");
        }
        return ok;
    }

    // ------------------------------------------------------------------ 2 + 3. menu and play checks

    [MenuItem("Tools/Fighting Game/Play Test Neural Opponents")]
    public static void PlayTest() => Begin(false);

    public static void RunAllBatch()
    {
        bool modelsOk = CheckModels();
        if (!modelsOk) failed = true;
        Begin(true);
    }

    private static void Begin(bool isBatch)
    {
        if (EditorApplication.isPlaying) { Debug.LogWarning("Stop Play mode first"); return; }
        if (!isBatch && !EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
        sceneBefore = EditorSceneManager.GetActiveScene().path;
        batch = isBatch;
        running = true;
        pendingStart = pendingFinish = false;
        failed = batch && failed;
        step = -1;
        results.Clear();
        // Keep static values (MatchSettings, this class) when entering Play mode; restored at the end
        savedOptionsEnabled = EditorSettings.enterPlayModeOptionsEnabled;
        savedOptions = EditorSettings.enterPlayModeOptions;
        EditorSettings.enterPlayModeOptionsEnabled = true;
        EditorSettings.enterPlayModeOptions = EnterPlayModeOptions.DisableDomainReload;
        Save();
        StartStep();
    }

    private static int MatchCount => Matches.GetLength(0);

    private static void StartStep()
    {
        stepStarted = EditorApplication.timeSinceStartup;
        p1Swapped = false;
        damageBy = new int[2];
        MatchSettings.mode = GameMode.Versus;
        if (step < 0)
        {
            MatchSettings.ClearPicks();
            MatchSettings.p1Controller = ControllerType.Player;
            MatchSettings.p2Controller = ControllerType.ScriptedCPU;
            EditorSceneManager.OpenScene(SelectScene);
        }
        else
        {
            var c = AssetDatabase.LoadAssetAtPath<CharacterData>(CharacterAsset);
            MatchSettings.p1 = c;
            MatchSettings.p2 = c;
            MatchSettings.p1Controller = Matches[step, 0];
            MatchSettings.p2Controller = Matches[step, 1];
            EditorSceneManager.OpenScene(FightScene);
        }
        Save();
        EditorApplication.isPlaying = true;
    }

    private static void Update()
    {
        if (!running) return;
        if (pendingFinish && !EditorApplication.isPlayingOrWillChangePlaymode)
        {
            pendingFinish = false;
            Finish();
            return;
        }
        if (pendingStart)
        {
            if (EditorApplication.isPlayingOrWillChangePlaymode) return;   // still leaving Play mode
            pendingStart = false;
            StartStep();
            return;
        }
        if (!EditorApplication.isPlaying || EditorApplication.isPaused) return;
        if (step < 0) { MenuCheck(); return; }

        var setup = Object.FindAnyObjectByType<MatchSetup>();
        var rm = Object.FindAnyObjectByType<RoundManager>();
        if (setup == null || rm == null || setup.P1 == null) return;
        Time.timeScale = TimeScale;

        if (!p1Swapped)
        {
            p1Swapped = true;
            rm.HitApplied += (h, type, dmg) => { if (h.attacker == setup.P1) damageBy[0] += dmg; else damageBy[1] += dmg; };
        }

        bool timeout = EditorApplication.timeSinceStartup - stepStarted > MatchTimeoutSeconds;
        if (rm.MatchWinnerIndex == -2 && !timeout) return;

        string c1 = Describe(setup.P1.Controller), c2 = Describe(setup.P2.Controller);
        bool rightControllers = IsController(setup.P1.Controller, Matches[step, 0]) && IsController(setup.P2.Controller, Matches[step, 1]);
        string winner = rm.MatchWinnerIndex == 1 ? "P2" : rm.MatchWinnerIndex == 0 ? "P1" : rm.MatchWinnerIndex == -1 ? "draw" : "unfinished";
        bool pass = rightControllers && !timeout;
        if (!pass) failed = true;
        string title = $"{MatchSettings.Describe(Matches[step, 0])} vs {MatchSettings.Describe(Matches[step, 1])}";
        Log($"MATCH {title,-28}: {(pass ? "PASS" : "FAIL")} - winner {winner}, rounds {rm.Wins(0)}-{rm.Wins(1)}, " +
            $"damage P1 {damageBy[0]} / P2 {damageBy[1]}, ticks {rm.MatchTick} | P1 = {c1} | P2 = {c2}" + (timeout ? " (TIMEOUT)" : ""));
        results.Add($"{{\"p1\":\"{Matches[step, 0]}\",\"p2\":\"{Matches[step, 1]}\",\"pass\":{(pass ? "true" : "false")}," +
                    $"\"winner\":{rm.MatchWinnerIndex},\"p1_rounds\":{rm.Wins(0)},\"p2_rounds\":{rm.Wins(1)}," +
                    $"\"damage_by_p1\":{damageBy[0]},\"damage_by_p2\":{damageBy[1]},\"ticks\":{rm.MatchTick}," +
                    $"\"p1_controller\":\"{c1}\",\"p2_controller\":\"{c2}\"}}");
        NextStep();
    }

    private static void MenuCheck()
    {
        var menu = Object.FindAnyObjectByType<CharacterSelectMenu>();
        if (menu == null || EditorApplication.timeSinceStartup - stepStarted < 1.0) return;
        Button b1 = null, b2 = null;
        foreach (var b in Object.FindObjectsByType<Button>(FindObjectsSortMode.None))
        {
            if (b.name == "P1 Controller") b1 = b;
            if (b.name == "P2 Controller") b2 = b;
        }
        var problems = new List<string>();
        var seen = new List<string>();
        if (b1 == null || b2 == null || !b1.interactable || !b2.interactable) problems.Add("buttons missing or not usable");
        else
        {
            string Label(Button b) => b.GetComponentInChildren<TMPro.TMP_Text>()?.text ?? "?";
            string State() => $"[{Label(b1)} | {Label(b2)}]";
            void Expect(ControllerType p1, ControllerType p2, string when)
            {
                seen.Add(State());
                if (MatchSettings.p1Controller != p1 || MatchSettings.p2Controller != p2)
                    problems.Add($"{when}: expected {p1}/{p2}, got {MatchSettings.p1Controller}/{MatchSettings.p2Controller}");
                if (MatchSettings.p1Controller == ControllerType.Player && MatchSettings.p2Controller == ControllerType.Player)
                    problems.Add("both sides are Player");
            }
            Expect(ControllerType.Player, ControllerType.ScriptedCPU, "start");
            // P1 is the Player, so P2 skips Player: CPU -> PPO -> DQN -> CPU
            b2.onClick.Invoke(); Expect(ControllerType.Player, ControllerType.PPO, "P2 click 1");
            b2.onClick.Invoke(); Expect(ControllerType.Player, ControllerType.DQN, "P2 click 2");
            b2.onClick.Invoke(); Expect(ControllerType.Player, ControllerType.ScriptedCPU, "P2 click 3 (skips Player)");
            // P1 becomes the CPU, so P2 may now be the Player
            b1.onClick.Invoke(); Expect(ControllerType.ScriptedCPU, ControllerType.ScriptedCPU, "P1 click 1");
            b2.onClick.Invoke(); b2.onClick.Invoke(); b2.onClick.Invoke();
            Expect(ControllerType.ScriptedCPU, ControllerType.Player, "P2 clicks 4-6 (Player allowed)");
            // P2 is the Player, so P1 skips Player: CPU -> PPO -> DQN -> CPU
            b1.onClick.Invoke(); Expect(ControllerType.PPO, ControllerType.Player, "P1 click 2");
            b1.onClick.Invoke(); Expect(ControllerType.DQN, ControllerType.Player, "P1 click 3");
            b1.onClick.Invoke(); Expect(ControllerType.ScriptedCPU, ControllerType.Player, "P1 click 4 (skips Player)");
        }
        bool ok = problems.Count == 0;
        if (!ok) failed = true;
        Log($"MENU controller buttons: {(ok ? "PASS" : "FAIL " + string.Join("; ", problems))} - {string.Join(" -> ", seen)}");
        NextStep();
    }

    private static bool IsController(IFighterController c, ControllerType type)
    {
        switch (type)
        {
            case ControllerType.Player: return c is PlayerController;
            case ControllerType.ScriptedCPU: return c is ScriptedCPU;
            default: return c is NeuralOpponent n && n.Kind.ToString() == type.ToString() && n.Decisions > 0;
        }
    }

    private static string Describe(IFighterController c) =>
        c is NeuralOpponent n ? $"{n.Kind} ({n.ModelName}, {n.Decisions} decisions)" : c?.GetType().Name ?? "none";

    private static void NextStep()
    {
        EditorApplication.isPlaying = false;
        Time.timeScale = 1f;
        step++;
        if (step < MatchCount)
        {
            pendingStart = true;
            Save();
            return;
        }
        pendingFinish = true;
        Save();
    }

    private static bool pendingFinish;

    private static void Finish()
    {
        running = false;
        SessionState.EraseBool(Key + "running");
        EditorSettings.enterPlayModeOptionsEnabled = savedOptionsEnabled;
        EditorSettings.enterPlayModeOptions = savedOptions;
        MatchSettings.ClearPicks();
        MatchSettings.p1Controller = ControllerType.Player;
        MatchSettings.p2Controller = ControllerType.ScriptedCPU;
        string path = Path.Combine(Directory.GetCurrentDirectory(), "Logs", "neural_opponent_playtest.json");
        Directory.CreateDirectory(Path.GetDirectoryName(path));
        File.WriteAllText(path, "{\"pass\":" + (failed ? "false" : "true") + ",\"matches\":[" + string.Join(",", results) + "]}");
        Log($"RESULT {(failed ? "FAIL" : "PASS")} - written to {path}");
        if (batch) EditorApplication.delayCall += () => EditorApplication.Exit(failed ? 1 : 0);
        else if (!string.IsNullOrEmpty(sceneBefore)) EditorApplication.delayCall += () => EditorSceneManager.OpenScene(sceneBefore);
    }

    // ------------------------------------------------------------------ helpers

    private static void Log(string line)
    {
        report.AppendLine(line);
        Debug.Log("[NeuralOpponentChecks] " + line);
    }

    private static int ArgMax(float[] v)
    {
        int best = 0;
        for (int i = 1; i < v.Length; i++) if (v[i] > v[best]) best = i;
        return best;
    }

    // JsonUtility can't read arrays of arrays: turn [[..],[..]] into [{"v":[..]},{"v":[..]}]
    private static string WrapArrays(string json)
    {
        foreach (string key in new[] { "\"obs\"", "\"outputs\"", "\"masks\"" })
        {
            int start = json.IndexOf(key + ": [[");
            if (start < 0) continue;
            int open = json.IndexOf("[[", start) + 1;
            var sb = new StringBuilder(json.Substring(0, open));
            int i = open;
            while (true)
            {
                int end = json.IndexOf(']', i);
                sb.Append("{\"v\":").Append(json, i, end - i + 1).Append('}');
                i = end + 1;
                if (json[i] == ']') { sb.Append(json.Substring(i)); break; }
                sb.Append(", ");
                i = json.IndexOf('[', i);
            }
            json = sb.ToString();
        }
        return json;
    }

    [System.Serializable] private class Row { public float[] v; }
    [System.Serializable] private class Vectors { public Row[] obs; public Row[] outputs; }
}
