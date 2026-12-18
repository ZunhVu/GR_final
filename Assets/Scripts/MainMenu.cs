using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.InputSystem;
using UnityEngine.SceneManagement;
using UnityEngine.UI;

// The title screen, with five pages:
//   first page     Play, Options, Controls, Exit
//   mode page      (after Play)     Versus → against the CPU, Training → against the dummy, Replays, Back
//   replays page   (after Replays)  the saved matches, newest first, to watch again or delete (ReplayMenu, on that page),
//                                   Back returns to the mode page
//                  (while a "Delete?" question is up, Back / Escape answers No instead of leaving)
//   options page   (after Options)  music and effects volume, Back
//   controls page  (after Controls) the key layout (ControlsMenu, on that page), Back
//                  (while changing the layout, Back / Escape cancels the change instead of leaving)
// Versus / Training go to the character select screen. Back (or Escape) returns to the first page (from the replays
// page: to the mode page). Exit closes the game.
// Put it on any object in the Menu scene that stays visible (not on a page) and drag the buttons, sliders and pages in.
// The options and controls pages and their fields are optional: without them the menu works as before.
public class MainMenu : MonoBehaviour
{
    [Header("first page")]
    [Tooltip("Holds Play, Options, Controls and Exit; hidden while another page is open. Optional: leave empty to keep them on screen.")]
    [SerializeField] private GameObject mainPage;
    [SerializeField] private Button playButton;
    [SerializeField] private Button optionsButton;
    [SerializeField] private Button controlsButton;
    [SerializeField] private Button exitButton;

    [Header("mode page (shown after Play)")]
    [Tooltip("Holds Versus, Training, Replays and Back. Hidden at the start.")]
    [SerializeField] private GameObject modePage;
    [SerializeField] private Button versusButton;
    [SerializeField] private Button trainingButton;
    [Tooltip("Opens the replays page")]
    [SerializeField] private Button replaysButton;
    [SerializeField] private Button backButton;

    [Header("replays page (shown after Replays)")]
    [Tooltip("Holds the list of saved matches (with the ReplayMenu script) and a Back button. Hidden at the start.")]
    [SerializeField] private GameObject replaysPage;
    [SerializeField] private Button replaysBackButton;

    [Header("options page (shown after Options)")]
    [Tooltip("Holds the volume sliders and a Back button. Hidden at the start.")]
    [SerializeField] private GameObject optionsPage;
    [SerializeField] private Slider musicSlider;
    [SerializeField] private Slider effectsSlider;
    [SerializeField] private Button optionsBackButton;

    [Header("controls page (shown after Controls)")]
    [Tooltip("Holds the key layout (with the ControlsMenu script) and a Back button. Hidden at the start.")]
    [SerializeField] private GameObject controlsPage;
    [SerializeField] private Button controlsBackButton;

    [Tooltip("Must match the scene's name and be in File > Build Profiles > Scene List")]
    [SerializeField] private string characterSelectScene = "CharacterSelect";

    private enum Page { Main, Modes, Replays, Options, Controls }

    private Page page = Page.Main;
    private ControlsMenu controlsMenu;   // on the controls page: Back cancels its layout change first
    private ReplayMenu replayMenu;       // on the replays page: Back answers No to its "Delete?" question first
    private int pageOpenedFrame = -1;   // the frame a page opened: the click or key press that opened it can't count twice

    private void Start()
    {
        if (playButton != null) playButton.onClick.AddListener(() => Show(Page.Modes));
        if (replaysButton != null) replaysButton.onClick.AddListener(() => Show(Page.Replays));
        if (replaysBackButton != null) replaysBackButton.onClick.AddListener(Back);
        if (optionsButton != null) optionsButton.onClick.AddListener(() => Show(Page.Options));
        if (controlsButton != null) controlsButton.onClick.AddListener(() => Show(Page.Controls));
        if (exitButton != null) exitButton.onClick.AddListener(Exit);
        if (versusButton != null) versusButton.onClick.AddListener(() => Play(GameMode.Versus));
        if (trainingButton != null) trainingButton.onClick.AddListener(() => Play(GameMode.Training));
        if (backButton != null) backButton.onClick.AddListener(Back);
        if (optionsBackButton != null) optionsBackButton.onClick.AddListener(Back);
        if (controlsBackButton != null) controlsBackButton.onClick.AddListener(Back);
        if (controlsPage != null) controlsMenu = controlsPage.GetComponentInChildren<ControlsMenu>(true);
        if (replaysPage != null) replayMenu = replaysPage.GetComponentInChildren<ReplayMenu>(true);
        SoundManager.BindVolumeSlider(musicSlider, true);
        SoundManager.BindVolumeSlider(effectsSlider, false);
        CheckWiring();
        ReplaySession.Clear();
        // Coming back from a replay: open the Replays page again
        bool backFromReplay = ReplaySession.ReturnToReplays && replaysPage != null;
        ReplaySession.ReturnToReplays = false;
        Show(backFromReplay ? Page.Replays : Page.Main, click: false);   // no click sound when the menu first appears
    }

    // Wiring mistakes that make the menu misbehave, reported in the Console
    private void CheckWiring()
    {
        if (modePage == gameObject || mainPage == gameObject || optionsPage == gameObject || controlsPage == gameObject ||
            replaysPage == gameObject)
            Debug.LogWarning("MainMenu: put this script on an object that stays visible, not on a page it hides");
        if (playButton != null && (playButton == versusButton || playButton == trainingButton || playButton == backButton))
            Debug.LogError("MainMenu: Play Button is also dragged into Versus / Training / Back. Drag the buttons from ModePage into those fields");
        if (mainPage != null)
        {
            if (modePage != null && modePage.transform.IsChildOf(mainPage.transform))
                Debug.LogError("MainMenu: ModePage is inside MainPage, so it is hidden with it. Move it out, directly under the Canvas");
            if (optionsPage != null && optionsPage.transform.IsChildOf(mainPage.transform))
                Debug.LogError("MainMenu: OptionsPage is inside MainPage, so it is hidden with it. Move it out, directly under the Canvas");
            if (controlsPage != null && controlsPage.transform.IsChildOf(mainPage.transform))
                Debug.LogError("MainMenu: ControlsPage is inside MainPage, so it is hidden with it. Move it out, directly under the Canvas");
            if (replaysPage != null && replaysPage.transform.IsChildOf(mainPage.transform))
                Debug.LogError("MainMenu: ReplaysPage is inside MainPage, so it is hidden with it. Move it out, directly under the Canvas");
        }
        if (modePage != null && replaysPage != null && replaysPage.transform.IsChildOf(modePage.transform))
            Debug.LogError("MainMenu: ReplaysPage is inside ModePage, so it is hidden with it. Move it out, directly under the Canvas");
        if (modePage != null && playButton != null && playButton.transform.IsChildOf(modePage.transform))
            Debug.LogError("MainMenu: Play Button is a button inside ModePage. Drag the Play button from MainPage instead");
        if (optionsButton != null && optionsPage == null)
            Debug.LogWarning("MainMenu: Options Button is set but Options Page is empty, so Options does nothing");
        if (controlsButton != null && controlsPage == null)
            Debug.LogWarning("MainMenu: Controls Button is set but Controls Page is empty, so Controls does nothing");
        if (replaysButton != null && replaysPage == null)
            Debug.LogWarning("MainMenu: Replays Button is set but Replays Page is empty, so Replays does nothing");
        if (replaysPage != null && replaysPage.GetComponentInChildren<ReplayMenu>(true) == null)
            Debug.LogWarning("MainMenu: the Replays Page has no ReplayMenu script, so its list stays empty");
    }

    private void Update()
    {
        // Escape on the mode, replays, options or controls page goes back, like the Back button
        // (not while the controls layout is waiting for a key: there Escape cancels that key)
        if (page != Page.Main && !ControlsMenu.BlocksEscape && Keyboard.current != null &&
            Keyboard.current.escapeKey.wasPressedThisFrame)
            Back();
    }

    private void Back()
    {
        if (page == Page.Main || Time.frameCount <= pageOpenedFrame + 1) return;
        // On the controls page while changing the layout, Back cancels the change and stays on the page
        if (page == Page.Controls && controlsMenu != null && controlsMenu.IsEditing)
        {
            controlsMenu.CancelEditing();
            return;
        }
        // On the replays page while "Delete?" is asked, Back answers No
        if (page == Page.Replays && replayMenu != null && replayMenu.IsConfirming)
        {
            replayMenu.CancelConfirm();
            return;
        }
        Page from = page;
        // From the replays page, Back returns to the mode page (where its button is)
        if (from == Page.Replays && modePage != null)
        {
            Show(Page.Modes);
            if (replaysButton != null && EventSystem.current != null) EventSystem.current.SetSelectedGameObject(replaysButton.gameObject);
            return;
        }
        Show(Page.Main);
        // back on the first page, select the button that opened the page we came from
        Button b = from == Page.Options ? optionsButton : from == Page.Controls ? controlsButton : playButton;
        if (b != null && EventSystem.current != null) EventSystem.current.SetSelectedGameObject(b.gameObject);
    }

    // Shows one page and hides the others
    private void Show(Page p, bool click = true)
    {
        if (p == Page.Options && optionsPage == null) return;
        if (p == Page.Controls && controlsPage == null) return;
        if (p == Page.Replays && replaysPage == null) return;
        if (p != Page.Main) pageOpenedFrame = Time.frameCount;
        if (click) SoundManager.Play(SoundManager.Sfx.Button);
        page = p;
        if (mainPage != null) mainPage.SetActive(p == Page.Main);
        if (modePage != null) modePage.SetActive(p == Page.Modes);
        if (optionsPage != null) optionsPage.SetActive(p == Page.Options);
        if (controlsPage != null) controlsPage.SetActive(p == Page.Controls);
        if (replaysPage != null) replaysPage.SetActive(p == Page.Replays);
        if (p == Page.Replays && replayMenu != null) replayMenu.Refresh();   // read the saved matches again

        // Select the first control of the page, so the keyboard works too (arrows + Enter; left / right moves a slider)
        Selectable first = p == Page.Modes ? versusButton
                         : p == Page.Options ? (musicSlider != null ? musicSlider : (Selectable)optionsBackButton)
                         : p == Page.Controls ? FirstButton(controlsPage, controlsBackButton)
                         : p == Page.Replays ? (replayMenu != null && replayMenu.FirstSelectable() != null
                                                ? replayMenu.FirstSelectable() : replaysBackButton)
                         : playButton;
        if (first != null && EventSystem.current != null) EventSystem.current.SetSelectedGameObject(first.gameObject);
    }

    // The first usable button on a page (e.g. Change Layout), or the fallback
    private static Selectable FirstButton(GameObject pageObject, Selectable fallback)
    {
        if (pageObject != null)
            foreach (Button b in pageObject.GetComponentsInChildren<Button>())
                if (b.interactable) return b;
        return fallback;
    }

    private void Play(GameMode mode)
    {
        if (Time.frameCount <= pageOpenedFrame + 1) return;   // the same click / Enter that opened the page
        SoundManager.Play(SoundManager.Sfx.Button);
        MatchSettings.mode = mode;
        MatchSettings.ClearPicks();   // start with fresh picks
        ReplaySession.Clear();
        SceneManager.LoadScene(characterSelectScene);
    }

    private void Exit()
    {
#if UNITY_EDITOR
        // Application.Quit does nothing in the editor, so stop Play mode instead
        UnityEditor.EditorApplication.isPlaying = false;
#else
        Application.Quit();
#endif
    }
}
