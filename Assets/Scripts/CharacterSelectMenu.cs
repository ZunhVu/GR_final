using System.Collections.Generic;
using TMPro;
using UnityEngine;
using UnityEngine.SceneManagement;
using UnityEngine.UI;

// Character select screen: player 1 picks, then the opponent's character (the CPU in Versus, the dummy in Training), then Start loads the fight.
// The mode itself was chosen on the main menu (MatchSettings.mode). In Versus, a button under each side cycles who controls
// it: Player, Scripted CPU, PPO agent or DQN agent (MatchSettings.p1Controller / p2Controller). Only one side can be the
// Player; with no Player, the two AIs play each other.
// Builds one button per character in the roster, so new characters show up without touching this script.
public class CharacterSelectMenu : MonoBehaviour
{
    [SerializeField] private CharacterRoster roster;
    [SerializeField] private string fightScene = "FightingScene";
    [Tooltip("Where Back goes when nothing is picked yet")]
    [SerializeField] private string menuScene = "Menu";

    [Header("UI")]
    [Tooltip("A UI Button. Its text is set to the character's name; a child Image named \"Portrait\" gets the portrait.")]
    [SerializeField] private Button characterButtonPrefab;
    [SerializeField] private Transform buttonContainer;    // e.g. an object with a Grid Layout Group
    [SerializeField] private TMP_Text instruction;         // "Player 1: choose your fighter" etc.
    [SerializeField] private Image p1Preview;              // optional
    [SerializeField] private Image p2Preview;              // optional
    [SerializeField] private Button startButton;
    [SerializeField] private Button backButton;
    [Tooltip("Versus only: cycles who controls P1 / P2 (Player, Scripted CPU, PPO agent, DQN agent). " +
             "Left empty, a copy of the Start button is made under that side's preview")]
    [SerializeField] private Button p1ControllerButton;
    [SerializeField] private Button p2ControllerButton;
    [Tooltip("How see-through Start and the character buttons are while they can't be pressed (0 = invisible, 1 = solid)")]
    [SerializeField, Range(0f, 1f)] private float unusableAlpha = 0.3f;

    private CharacterData p1, p2;
    private readonly List<Button> characterButtons = new List<Button>();

    private void Start()
    {
        ReplaySession.Clear();   // picking characters means a real match, not a replay
        foreach (CharacterData c in roster.characters)
        {
            if (c == null) continue;
            Button b = Instantiate(characterButtonPrefab, buttonContainer);
            b.name = c.displayName;
            TMP_Text label = b.GetComponentInChildren<TMP_Text>();
            if (label != null) label.text = c.displayName;
            Transform portrait = b.transform.Find("Portrait");
            if (portrait != null && portrait.TryGetComponent(out Image img) && c.portrait != null) img.sprite = c.portrait;
            CharacterData picked = c;   // copy for the listener below
            b.onClick.AddListener(() => Pick(picked));
            characterButtons.Add(b);
        }

        SetUpControllerButtons();
        if (startButton != null) startButton.onClick.AddListener(StartMatch);
        if (backButton != null) backButton.onClick.AddListener(Back);
        Refresh();
    }

    // The two controller selectors (Versus only). Made from copies of Start when none are set in the Inspector.
    private void SetUpControllerButtons()
    {
        if (MatchSettings.mode != GameMode.Versus)
        {
            if (p1ControllerButton != null) p1ControllerButton.gameObject.SetActive(false);
            if (p2ControllerButton != null) p2ControllerButton.gameObject.SetActive(false);
            return;
        }
        // Only one side can be the Player
        if (MatchSettings.p1Controller == ControllerType.Player && MatchSettings.p2Controller == ControllerType.Player)
            MatchSettings.p2Controller = ControllerType.ScriptedCPU;
        if (p1ControllerButton == null) p1ControllerButton = MakeControllerButton("P1 Controller", p1Preview, -1f);
        if (p2ControllerButton == null) p2ControllerButton = MakeControllerButton("P2 Controller", p2Preview, 1f);
        if (p1ControllerButton != null) p1ControllerButton.onClick.AddListener(() => NextController(0));
        if (p2ControllerButton != null) p2ControllerButton.onClick.AddListener(() => NextController(1));
    }

    // A copy of the Start button under a side's preview (or on that side of the screen without a preview)
    private Button MakeControllerButton(string name, Image preview, float side)
    {
        if (startButton == null) return null;
        Button b = Instantiate(startButton, startButton.transform.parent);
        b.name = name;
        b.onClick.RemoveAllListeners();
        var rect = (RectTransform)b.transform;
        var startRect = (RectTransform)startButton.transform;
        Vector2 pos = new Vector2(300f * side, -75f);
        if (preview != null && preview.transform.parent == startButton.transform.parent)
        {
            var p = (RectTransform)preview.transform;
            pos = new Vector2(p.anchoredPosition.x, p.anchoredPosition.y - p.sizeDelta.y * 0.5f - 45f);
        }
        rect.anchoredPosition = pos;
        rect.sizeDelta = new Vector2(Mathf.Max(startRect.sizeDelta.x, 180f), startRect.sizeDelta.y * 0.85f);
        TMP_Text label = b.GetComponentInChildren<TMP_Text>();
        if (label != null)
        {
            label.enableAutoSizing = true;
            label.fontSizeMax = label.fontSize;
            label.fontSizeMin = 10f;
        }
        return b;
    }

    private void NextController(int side)
    {
        SoundManager.Play(SoundManager.Sfx.Button);
        if (side == 0) MatchSettings.p1Controller = MatchSettings.Next(MatchSettings.p1Controller, MatchSettings.p2Controller);
        else MatchSettings.p2Controller = MatchSettings.Next(MatchSettings.p2Controller, MatchSettings.p1Controller);
        Refresh();
    }

    private void Pick(CharacterData c)
    {
        SoundManager.Play(SoundManager.Sfx.CharacterPick);
        if (p1 == null) p1 = c;
        else if (p2 == null) p2 = c;
        Refresh();
    }

    private void Back()
    {
        SoundManager.Play(SoundManager.Sfx.Button);
        // Undo the last pick; with nothing picked, leave for the title screen
        if (p2 != null) p2 = null;
        else if (p1 != null) p1 = null;
        else
        {
            SceneManager.LoadScene(menuScene);
            return;
        }
        Refresh();
    }

    private void StartMatch()
    {
        if (p1 == null || p2 == null) return;
        SoundManager.Play(SoundManager.Sfx.SelectFinish);   // keeps playing into the fight scene
        MatchSettings.p1 = p1;
        MatchSettings.p2 = p2;
        SceneManager.LoadScene(fightScene);
    }

    // Updates the text, previews and which controls are shown for the current step
    private void Refresh()
    {
        bool bothPicked = p1 != null && p2 != null;
        bool training = MatchSettings.mode == GameMode.Training;
        if (instruction != null)
            instruction.text = (training ? "TRAINING - " : "VERSUS - ") +
                               (p1 == null ? (training ? "choose your fighter" : "choose P1's fighter (left)")
                              : p2 == null ? (training ? "choose the dummy's fighter" : "choose P2's fighter (right)")
                              : training ? p1.displayName + " vs " + p2.displayName
                              : $"{p1.displayName} ({MatchSettings.Describe(MatchSettings.p1Controller)}) vs " +
                                $"{p2.displayName} ({MatchSettings.Describe(MatchSettings.p2Controller)})");

        SetPreview(p1Preview, p1);
        SetPreview(p2Preview, p2);
        foreach (Button b in characterButtons) SetUsable(b, !bothPicked);   // faded once both are picked
        SetUsable(startButton, bothPicked);
        SetUsable(backButton, true);   // always usable: undoes a pick, or returns to the menu
        if (!training)
        {
            SetControllerLabel(p1ControllerButton, "P1", MatchSettings.p1Controller);
            SetControllerLabel(p2ControllerButton, "P2", MatchSettings.p2Controller);
        }
    }

    // Keeps the button on screen; when it can't be used yet it's faded out and ignores clicks
    private void SetUsable(Button button, bool usable)
    {
        if (button == null) return;
        button.interactable = usable;
        // A Canvas Group fades the whole button, its text included
        CanvasGroup group = button.GetComponent<CanvasGroup>();
        if (group == null) group = button.gameObject.AddComponent<CanvasGroup>();
        group.alpha = usable ? 1f : unusableAlpha;
    }

    private void SetControllerLabel(Button b, string side, ControllerType type)
    {
        if (b == null) return;
        SetUsable(b, true);
        TMP_Text label = b.GetComponentInChildren<TMP_Text>();
        if (label != null) label.text = side + ": " + MatchSettings.Describe(type);
    }

    private static void SetPreview(Image img, CharacterData c)
    {
        if (img == null) return;
        img.enabled = c != null && c.portrait != null;
        if (img.enabled) img.sprite = c.portrait;
    }
}
