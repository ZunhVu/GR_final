using TMPro;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.InputSystem;
using UnityEngine.SceneManagement;
using UnityEngine.UI;

/// <summary>
/// The pause menu of the fight scene. Escape (or Start on a gamepad) opens and closes it.
/// While it is open:
///   - the game is frozen: Time.timeScale = 0 stops FixedUpdate, so the round timer, the fighters, the AI and the
///     match log all stop on the same tick and go on from exactly there (nothing in the fight is changed);
///   - the music plays quieter and the fight sounds pause (SoundManager.SetPaused);
///   - Continue closes it, Character Select / Main Menu leave the fight, and two sliders set the music and
///     effects volume (saved, so they stay the next time the game starts).
/// Setup: put this script on the Canvas (NOT on the panel: a hidden object stops running its scripts, so the menu
/// could never open again). Make a panel under the Canvas holding the buttons and sliders, untick it, and drag
/// everything into the fields below. Every button and slider is optional: leave one empty and it is simply not used.
/// </summary>
public class PauseMenu : MonoBehaviour
{
    [SerializeField] private RoundManager roundManager;
    [Tooltip("The object holding the buttons and sliders (and maybe a dark background). Shown and hidden by this script.")]
    [SerializeField] private GameObject panel;

    [Header("buttons")]
    [SerializeField] private Button continueButton;
    [SerializeField] private Button characterSelectButton;
    [SerializeField] private Button mainMenuButton;

    [Header("volume sliders (0 to 1)")]
    [SerializeField] private Slider musicSlider;
    [SerializeField] private Slider effectsSlider;

    [Header("scenes (must be in File > Build Profiles > Scene List)")]
    [SerializeField] private string characterSelectScene = "CharacterSelect";
    [SerializeField] private string mainMenuScene = "Menu";

    [Header("during a replay")]
    [Tooltip("The Main Menu button's text during a replay (it goes back to the Replays page). Empty: keep the text")]
    [SerializeField] private string replayExitLabel = "Exit";

    public bool IsOpen { get; private set; }

    private void Awake()
    {
        if (roundManager == null) roundManager = FindAnyObjectByType<RoundManager>();
        if (panel == gameObject)
            Debug.LogWarning("PauseMenu: put this script on the Canvas, not on the panel it hides " +
                             "(a hidden object stops running its scripts, so the menu would never come back)");

        if (continueButton != null) continueButton.onClick.AddListener(Continue);
        if (characterSelectButton != null) characterSelectButton.onClick.AddListener(() => Leave(characterSelectScene));
        if (mainMenuButton != null) mainMenuButton.onClick.AddListener(() => Leave(mainMenuScene));
        SoundManager.BindVolumeSlider(musicSlider, true);
        SoundManager.BindVolumeSlider(effectsSlider, false);

        if (panel != null) panel.SetActive(false);

        if (ReplaySession.IsActive) SetUpForReplay();
    }

    // During a replay there is no character select to go back to: that button is hidden (its place is kept, so the
    // other buttons don't move), and Main Menu becomes Exit, which returns to the Replays page
    private void SetUpForReplay()
    {
        if (characterSelectButton != null)
        {
            CanvasGroup g = characterSelectButton.GetComponent<CanvasGroup>();
            if (g == null) g = characterSelectButton.gameObject.AddComponent<CanvasGroup>();
            g.alpha = 0f;
            g.blocksRaycasts = false;
            characterSelectButton.interactable = false;   // skipped by the keyboard / gamepad too
        }
        if (mainMenuButton != null && !string.IsNullOrEmpty(replayExitLabel))
        {
            TMP_Text label = mainMenuButton.GetComponentInChildren<TMP_Text>(true);
            if (label != null) label.text = replayExitLabel;
        }
    }

    private void Update()
    {
        bool toggle = (Keyboard.current != null && Keyboard.current.escapeKey.wasPressedThisFrame) ||
                      (Gamepad.current != null && Gamepad.current.startButton.wasPressedThisFrame);
        if (!toggle) return;
        if (IsOpen) Continue();
        else if (CanOpen()) Open();
    }

    // Not while the Retry / Quit menu (or a replay's end menu) is up at the end of a match: that menu is already a pause
    private bool CanOpen() => !ReplayPlayer.EndShown && (roundManager == null || !roundManager.WaitingForRetry);

    private void Open()
    {
        IsOpen = true;
        Time.timeScale = 0f;
        SoundManager.SetPaused(true);
        SoundManager.Play(SoundManager.Sfx.Button);
        if (panel != null) panel.SetActive(true);

        // Select Continue so the menu works with the keyboard / gamepad too (arrows + Enter, or the stick + South)
        if (continueButton != null && EventSystem.current != null)
            EventSystem.current.SetSelectedGameObject(continueButton.gameObject);
    }

    private void Continue()
    {
        if (!IsOpen) return;
        SoundManager.Play(SoundManager.Sfx.Button);
        Close();
    }

    private void Close()
    {
        IsOpen = false;
        if (panel != null) panel.SetActive(false);
        if (EventSystem.current != null) EventSystem.current.SetSelectedGameObject(null);
        Time.timeScale = 1f;
        SoundManager.SetPaused(false);
    }

    private void Leave(string scene)
    {
        SoundManager.Play(SoundManager.Sfx.Button);
        if (!Application.CanStreamedLevelBeLoaded(scene))
        {
            Debug.LogError("PauseMenu: scene \"" + scene + "\" is not in the Build Profiles scene list");
            return;
        }
        Close();   // time must run again, or the next scene would load frozen
        if (ReplaySession.IsActive) { ReplayPlayer.LeaveToMenu(mainMenuScene); return; }
        if (scene == characterSelectScene) MatchSettings.ClearPicks();   // pick again (the mode and controllers stay)
        SceneManager.LoadScene(scene);
    }

    // Leaving the scene any other way (or stopping Play mode) must never leave the game frozen
    private void OnDestroy()
    {
        if (IsOpen)
        {
            Time.timeScale = 1f;
            SoundManager.SetPaused(false);
        }
    }
}
