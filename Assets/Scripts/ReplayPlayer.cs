using TMPro;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.InputSystem;
using UnityEngine.SceneManagement;
using UnityEngine.UI;

/// <summary>
/// Runs a replay in the fight scene (MatchSetup has already spawned the fighters with ReplayController on both sides):
///   - shows a "REPLAY" label (and who is playing) while the replay runs;
///   - restarts a round on the tick the recording did (R during the recorded match);
///   - checks every round against the recording (winner, health left) and says whether the replay matched;
///   - at the end (the winner shown, or the end of an unfinished recording) shows a menu: Watch Again / Back
///     (Back, or Escape, returns to the main menu's Replays page).
/// Pause and Continue work as in a normal match, with the PauseMenu (Escape).
/// When no replay was picked, this script does nothing and hides its objects, so it can stay in the scene.
/// Setup: put it on the Canvas (not on the panel it hides) and drag in the label, the panel and its buttons.
/// </summary>
public class ReplayPlayer : MonoBehaviour
{
    [SerializeField] private RoundManager roundManager;

    [Header("during the replay")]
    [Tooltip("Shown only during a replay, e.g. a text \"REPLAY\". Optional.")]
    [SerializeField] private GameObject replayLabel;
    [Tooltip("Optional: filled in with the date and who played, e.g. \"2026-12-17 14:03  Player vs PPO agent\"")]
    [SerializeField] private TMP_Text infoText;

    [Header("end of the replay")]
    [Tooltip("Holds the buttons below (and maybe a background). Hidden until the replay ends.")]
    [SerializeField] private GameObject endPanel;
    [SerializeField] private Button watchAgainButton;
    [SerializeField] private Button backButton;
    [Tooltip("Optional: \"The replay matches the recording\" or where it differed")]
    [SerializeField] private TMP_Text checkText;

    [Header("scenes (must be in File > Build Profiles > Scene List)")]
    [SerializeField] private string menuScene = "Menu";

    // True while the end menu is up (the pause menu doesn't open then)
    public static bool EndShown { get; private set; }

    private MatchRecorder.MatchLog log;
    private bool active, ended;
    private int roundsChecked;
    private string mismatch;   // the first difference from the recording, or null
    private int[] restartTicks = new int[0];
    private int nextRestart;

    private void Awake()
    {
        EndShown = false;
        if (roundManager == null) roundManager = FindAnyObjectByType<RoundManager>();
        active = ReplaySession.IsActive && roundManager != null;
        if (endPanel == gameObject)
            Debug.LogWarning("ReplayPlayer: put this script on the Canvas, not on the panel it hides");
        if (watchAgainButton != null) watchAgainButton.onClick.AddListener(WatchAgain);
        if (backButton != null) backButton.onClick.AddListener(Back);
        if (endPanel != null) endPanel.SetActive(false);
        if (replayLabel != null) replayLabel.SetActive(active);
        if (infoText != null) infoText.gameObject.SetActive(active);
        if (!active) return;

        log = ReplaySession.Log;
        restartTicks = RoundRestartTicks(log);
        if (infoText != null)
            infoText.text = log.date + "  " + ReplaySession.ControllerName(log.players[0].controller) + " vs " +
                            ReplaySession.ControllerName(log.players[1].controller);
        for (int i = 0; i < 2; i++)
        {
            CharacterData c = i == 0 ? ReplaySession.P1 : ReplaySession.P2;
            if (!ReplaySession.SameNumbers(log.players[i], c))
                Debug.LogWarning($"Replay: P{i + 1} {c.displayName} has different gameplay numbers than when this match " +
                                 "was recorded, so the replay may not play out the same");
        }
    }

    private void OnEnable()
    {
        if (roundManager == null) return;
        roundManager.BeforeTick += OnBeforeTick;
        roundManager.TickFinished += OnTickFinished;
        roundManager.RoundEnded += OnRoundEnded;
    }

    private void OnDisable()
    {
        if (roundManager == null) return;
        roundManager.BeforeTick -= OnBeforeTick;
        roundManager.TickFinished -= OnTickFinished;
        roundManager.RoundEnded -= OnRoundEnded;
    }

    private void OnDestroy() => EndShown = false;

    // The recording's R presses: the round restarted right before these ticks
    private static int[] RoundRestartTicks(MatchRecorder.MatchLog log)
    {
        var list = new System.Collections.Generic.List<int>();
        foreach (string e in log.events)
        {
            // "   412  restart   Round restarted (R) before this tick" (Shift + R ends the log, so it needs nothing)
            string[] parts = e.Trim().Split(new[] { ' ' }, 3, System.StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length >= 3 && parts[1] == "restart" && parts[2].StartsWith("Round") && int.TryParse(parts[0], out int t))
                list.Add(t);
        }
        list.Sort();
        return list.ToArray();
    }

    private void OnBeforeTick()
    {
        if (!active || ended) return;
        while (nextRestart < restartTicks.Length && restartTicks[nextRestart] <= roundManager.MatchTick)
        {
            nextRestart++;
            roundManager.RestartRound();
        }
    }

    private void OnRoundEnded(int winner)
    {
        if (!active || ended) return;
        int i = roundsChecked++;
        if (mismatch != null) return;
        if (i >= log.rounds.Count) { mismatch = $"round {i + 1} ended, but it didn't in the recording"; return; }

        MatchRecorder.RoundResult r = log.rounds[i];
        int h1 = Health(0), h2 = Health(1);
        if (r.winner != winner || r.health[0] != h1 || r.health[1] != h2)
            mismatch = $"round {r.round}: recorded {Who(r.winner)} ({r.health[0]} - {r.health[1]} health), " +
                       $"replayed {Who(winner)} ({h1} - {h2})";
    }

    private void OnTickFinished()
    {
        if (!active || ended) return;
        int ticksDone = roundManager.MatchTick + 1;
        // An unfinished recording (left or restarted before the end): stop where it stopped
        if (!log.finished && ticksDone >= log.totalTicks) { roundManager.Halted = true; End(); return; }
        // A finished one goes on until the winner has been shown (checked in Update). Safety net if it never ends:
        if (log.finished && ticksDone >= log.totalTicks + roundManager.MatchOverTicks + 120)
        {
            if (mismatch == null) mismatch = "the match didn't end when the recording did";
            roundManager.Halted = true;
            End();
        }
    }

    private void Update()
    {
        if (!active) return;
        if (!ended && roundManager.WaitingForRetry) End();
        // Escape on the end menu goes back, like Back
        else if (ended && Keyboard.current != null && Keyboard.current.escapeKey.wasPressedThisFrame) Back();
    }

    private void End()
    {
        ended = true;
        EndShown = true;
        if (mismatch == null && roundsChecked < log.rounds.Count)
            mismatch = $"only {roundsChecked} of the recorded {log.rounds.Count} rounds were played";
        if (checkText != null)
            checkText.text = mismatch == null
                ? (log.rounds.Count > 0 ? "The replay matches the recording" : "End of the recording")
                : "Differs from the recording: " + mismatch;
        if (mismatch != null) Debug.LogWarning("Replay differs from " + ReplaySession.LogPath + ": " + mismatch);
        else Debug.Log("Replay matches the recording (" + roundsChecked + " rounds)");

        if (endPanel != null) endPanel.SetActive(true);
        Selectable first = watchAgainButton != null ? watchAgainButton : backButton;
        if (first != null && EventSystem.current != null) EventSystem.current.SetSelectedGameObject(first.gameObject);
    }

    private void WatchAgain()
    {
        SoundManager.Play(SoundManager.Sfx.Button);
        SceneManager.LoadScene(SceneManager.GetActiveScene().name);   // the same replay from the start
    }

    private void Back()
    {
        SoundManager.Play(SoundManager.Sfx.Button);
        LeaveToMenu(menuScene);
    }

    // Back to the main menu, which opens the Replays page again. Also used by the PauseMenu during a replay.
    public static void LeaveToMenu(string scene)
    {
        ReplaySession.Clear();
        ReplaySession.ReturnToReplays = true;
        if (Application.CanStreamedLevelBeLoaded(scene)) SceneManager.LoadScene(scene);
        else Debug.LogError("ReplayPlayer: scene \"" + scene + "\" is not in the Build Profiles scene list");
    }

    private int Health(int i)
    {
        BaseFighter f = roundManager.GetFighter(i);
        return f != null && f.FighterHealth != null ? f.FighterHealth.Current : 0;
    }

    private static string Who(int winner) => winner == -1 ? "draw" : "P" + (winner + 1) + " wins";
}
