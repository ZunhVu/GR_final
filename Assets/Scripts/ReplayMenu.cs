using System.Collections.Generic;
using System.IO;
using TMPro;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.SceneManagement;
using UnityEngine.UI;

/// <summary>
/// The Replays page of the main menu: a scrolling list of the saved matches (the MatchRecorder logs), newest first.
/// Each row shows the date, the characters and who controlled them, with a Watch button (plays the match again
/// in the fight scene) and a Delete button. Delete All removes the whole history.
/// MainMenu opens and closes the page and calls Refresh when it opens.
///
/// Setup (on the Replays page):
///   - a Scroll View; its Content gets a Vertical Layout Group and a Content Size Fitter (Vertical Fit: Preferred Size)
///   - a row template inside the Content, with the ReplayRow script, its texts and Watch / Delete buttons; untick it
///   - optional: an "empty" text, a Delete All button, and a confirm panel (text + Yes / No) for deleting
/// In the Editor, deleted logs are moved to MatchLogs/deleted (they are the playtest data: nothing is lost by mistake);
/// in a build they are deleted for good.
/// </summary>
public class ReplayMenu : MonoBehaviour
{
    [Tooltip("The roster (Assets/Data/Roster): a replay finds its characters in it by name")]
    [SerializeField] private CharacterRoster roster;

    [Header("list")]
    [SerializeField] private ScrollRect scrollRect;
    [Tooltip("The Scroll View's Content: the rows are added here")]
    [SerializeField] private RectTransform listContent;
    [Tooltip("The row to copy (with ReplayRow). Untick it: the copies are shown, not the template.")]
    [SerializeField] private ReplayRow rowTemplate;
    [Tooltip("Optional: shown when there are no saved matches, e.g. \"No matches played yet\"")]
    [SerializeField] private GameObject emptyText;
    [SerializeField] private Button deleteAllButton;

    [Header("confirm before deleting (optional: without a panel, Delete deletes right away)")]
    [SerializeField] private GameObject confirmPanel;
    [SerializeField] private TMP_Text confirmText;
    [SerializeField] private Button confirmYesButton;
    [SerializeField] private Button confirmNoButton;
    [Tooltip("Also ask before deleting one match (Delete All always asks when there is a confirm panel)")]
    [SerializeField] private bool confirmEachDelete = true;

    [Header("where")]
    [Tooltip("The fight scene. Must be in File > Build Profiles > Scene List")]
    [SerializeField] private string fightScene = "FightingScene";
    [SerializeField] private string folderName = MatchRecorder.DefaultFolderName;
    [Tooltip("Editor only: move deleted logs into MatchLogs/deleted instead of deleting them")]
    [SerializeField] private bool keepDeletedInEditor = true;

    private class Entry
    {
        public string path;
        public MatchRecorder.MatchLog log;
        public System.DateTime date;
        public ReplayRow row;
    }

    private readonly List<Entry> entries = new List<Entry>();
    private System.Action pendingDelete;   // what Yes on the confirm panel does
    private Selectable selectAfterConfirm;
    private GameObject lastSelected;

    public bool IsConfirming => confirmPanel != null && confirmPanel.activeSelf;

    private void Awake()
    {
        if (rowTemplate != null) rowTemplate.gameObject.SetActive(false);
        if (confirmPanel != null) confirmPanel.SetActive(false);
        if (deleteAllButton != null) deleteAllButton.onClick.AddListener(AskDeleteAll);
        if (confirmYesButton != null) confirmYesButton.onClick.AddListener(ConfirmYes);
        if (confirmNoButton != null) confirmNoButton.onClick.AddListener(CancelConfirm);
        if (listContent == null && scrollRect != null) listContent = scrollRect.content;
        if (roster == null) Debug.LogWarning("ReplayMenu: drag the Roster (Assets/Data/Roster) into the Roster field, or no replay can find its characters");
        if (rowTemplate == null || listContent == null) Debug.LogWarning("ReplayMenu: Row Template or List Content is empty, so the list can't be built");
    }

    private void OnDisable()
    {
        if (confirmPanel != null) confirmPanel.SetActive(false);
        pendingDelete = null;
    }

    // ---------- the list ----------

    // Reads the log folder again and rebuilds the rows. MainMenu calls it when the page opens.
    public void Refresh()
    {
        foreach (Entry e in entries) if (e.row != null) Destroy(e.row.gameObject);
        entries.Clear();

        string folder = MatchRecorder.LogFolder(folderName);
        if (Directory.Exists(folder))
            foreach (string path in Directory.GetFiles(folder, "*.json"))
            {
                MatchRecorder.MatchLog log = ReplaySession.Load(path);
                if (log != null) entries.Add(new Entry { path = path, log = log, date = ReplaySession.Date(log) });
            }

        // Newest first (same date: the file name, which has the time in it)
        entries.Sort((a, b) =>
        {
            int c = b.date.CompareTo(a.date);
            return c != 0 ? c : string.CompareOrdinal(Path.GetFileName(b.path), Path.GetFileName(a.path));
        });

        if (rowTemplate != null && listContent != null)
            foreach (Entry e in entries) e.row = MakeRow(e);

        if (scrollRect != null) scrollRect.verticalNormalizedPosition = 1f;   // back to the top
        UpdateState();
    }

    private ReplayRow MakeRow(Entry e)
    {
        ReplayRow row = Instantiate(rowTemplate, listContent);
        row.gameObject.SetActive(true);
        row.name = "Replay " + Path.GetFileNameWithoutExtension(e.path);
        row.Path = e.path;

        MatchRecorder.PlayerInfo p1 = e.log.players[0], p2 = e.log.players[1];
        CharacterData c1 = ReplaySession.FindCharacter(roster, p1.character);
        CharacterData c2 = ReplaySession.FindCharacter(roster, p2.character);
        bool canWatch = c1 != null && c2 != null;
        bool sameNumbers = canWatch && ReplaySession.SameNumbers(p1, c1) && ReplaySession.SameNumbers(p2, c2);

        if (row.dateText != null)
            row.dateText.text = e.log.date != null && e.log.date.Length >= 16 ? e.log.date.Substring(0, 16) : e.log.date;
        if (row.charactersText != null) row.charactersText.text = p1.displayName + " vs " + p2.displayName;
        if (row.controllersText != null)
            row.controllersText.text = ReplaySession.ControllerName(p1.controller) + " vs " + ReplaySession.ControllerName(p2.controller);
        if (row.resultText != null)
            row.resultText.text = !canWatch ? "Character missing"
                : ReplaySession.ResultText(e.log) + (sameNumbers ? "" : "  (older version)");

        if (row.watchButton != null)
        {
            row.watchButton.interactable = canWatch;
            row.watchButton.onClick.AddListener(() => Watch(e));
        }
        if (row.deleteButton != null) row.deleteButton.onClick.AddListener(() => AskDelete(e));
        return row;
    }

    // Empty text, Delete All, and up / down between rows for the keyboard
    private void UpdateState()
    {
        if (emptyText != null) emptyText.SetActive(entries.Count == 0);
        if (deleteAllButton != null) deleteAllButton.interactable = entries.Count > 0;

        for (int i = 0; i < entries.Count; i++)
        {
            ReplayRow row = entries[i].row;
            if (row == null) continue;
            ReplayRow up = i > 0 ? entries[i - 1].row : null;
            ReplayRow down = i + 1 < entries.Count ? entries[i + 1].row : null;
            Selectable below = deleteAllButton != null && deleteAllButton.interactable ? deleteAllButton : null;
            Link(row.watchButton, up != null ? up.watchButton : null, down != null ? down.watchButton : below, null, row.deleteButton);
            Link(row.deleteButton, up != null ? up.deleteButton : null, down != null ? down.deleteButton : below, row.watchButton, null);
        }
    }

    private static void Link(Selectable s, Selectable up, Selectable down, Selectable left, Selectable right)
    {
        if (s == null) return;
        s.navigation = new Navigation
        {
            mode = Navigation.Mode.Explicit,
            selectOnUp = up, selectOnDown = down, selectOnLeft = left, selectOnRight = right,
        };
    }

    // What MainMenu selects when the page opens: the newest match's Watch button (or Delete All / nothing)
    public Selectable FirstSelectable()
    {
        foreach (Entry e in entries)
            if (e.row != null && e.row.watchButton != null && e.row.watchButton.interactable) return e.row.watchButton;
        return deleteAllButton != null && deleteAllButton.interactable ? deleteAllButton : null;
    }

    // ---------- watching ----------

    private void Watch(Entry e)
    {
        if (IsConfirming) return;
        CharacterData c1 = ReplaySession.FindCharacter(roster, e.log.players[0].character);
        CharacterData c2 = ReplaySession.FindCharacter(roster, e.log.players[1].character);
        if (c1 == null || c2 == null) return;
        if (!Application.CanStreamedLevelBeLoaded(fightScene))
        {
            Debug.LogError("ReplayMenu: scene \"" + fightScene + "\" is not in the Build Profiles scene list");
            return;
        }
        SoundManager.Play(SoundManager.Sfx.Button);
        ReplaySession.Begin(e.path, e.log, c1, c2);
        SceneManager.LoadScene(fightScene);
    }

    // ---------- deleting ----------

    private void AskDelete(Entry e)
    {
        if (IsConfirming) return;
        SoundManager.Play(SoundManager.Sfx.Button);
        string what = (e.log.date ?? "") + "  " + e.log.players[0].displayName + " vs " + e.log.players[1].displayName;
        if (confirmEachDelete && confirmPanel != null) Ask("Delete this match?\n" + what, () => Delete(e), e.row != null ? e.row.deleteButton : null);
        else Delete(e);
    }

    private void AskDeleteAll()
    {
        if (IsConfirming || entries.Count == 0) return;
        SoundManager.Play(SoundManager.Sfx.Button);
        if (confirmPanel != null) Ask("Delete all " + entries.Count + " matches?", DeleteAll, deleteAllButton);
        else DeleteAll();
    }

    private void Delete(Entry e)
    {
        int index = entries.IndexOf(e);
        RemoveFile(e.path);
        if (e.row != null) Destroy(e.row.gameObject);
        entries.Remove(e);
        UpdateState();

        // Select the row that took its place (or the one above, or Delete All)
        ReplayRow nextRow = entries.Count > 0 ? entries[Mathf.Min(index, entries.Count - 1)].row : null;
        Select(nextRow != null ? nextRow.deleteButton : FirstSelectable());
    }

    private void DeleteAll()
    {
        foreach (Entry e in entries)
        {
            RemoveFile(e.path);
            if (e.row != null) Destroy(e.row.gameObject);
        }
        entries.Clear();
        UpdateState();
        Select(null);
    }

    private void RemoveFile(string path)
    {
        try
        {
            if (!File.Exists(path)) return;
            if (Application.isEditor && keepDeletedInEditor)
            {
                string bin = Path.Combine(Path.GetDirectoryName(path), "deleted");
                Directory.CreateDirectory(bin);
                string to = Path.Combine(bin, Path.GetFileName(path));
                if (File.Exists(to)) File.Delete(to);
                File.Move(path, to);
            }
            else File.Delete(path);
        }
        catch (System.Exception ex)
        {
            Debug.LogError("ReplayMenu: couldn't delete " + Path.GetFileName(path) + ": " + ex.Message);
        }
    }

    // ---------- the confirm panel ----------

    private void Ask(string question, System.Action yes, Selectable returnTo)
    {
        pendingDelete = yes;
        selectAfterConfirm = returnTo;
        if (confirmText != null) confirmText.text = question;
        confirmPanel.SetActive(true);
        Select(confirmNoButton != null ? confirmNoButton : confirmYesButton);   // No first, so Enter doesn't delete by accident
    }

    private void ConfirmYes()
    {
        System.Action action = pendingDelete;
        pendingDelete = null;
        SoundManager.Play(SoundManager.Sfx.Button);
        if (confirmPanel != null) confirmPanel.SetActive(false);
        action?.Invoke();
    }

    // No, Back or Escape while the confirm panel is up
    public void CancelConfirm()
    {
        if (!IsConfirming) return;
        pendingDelete = null;
        SoundManager.Play(SoundManager.Sfx.Button);
        confirmPanel.SetActive(false);
        Select(selectAfterConfirm);
    }

    private static void Select(Selectable s)
    {
        if (EventSystem.current == null) return;
        EventSystem.current.SetSelectedGameObject(s != null && s.isActiveAndEnabled ? s.gameObject : null);
    }

    // ---------- keyboard: keep the selected row on screen ----------

    private void LateUpdate()
    {
        if (scrollRect == null || listContent == null || EventSystem.current == null) return;
        GameObject sel = EventSystem.current.currentSelectedGameObject;
        if (sel == lastSelected) return;
        lastSelected = sel;
        if (sel == null || !sel.transform.IsChildOf(listContent)) return;

        // the row (the direct child of the Content) that holds the selected button
        Transform t = sel.transform;
        while (t.parent != null && t.parent != listContent) t = t.parent;
        if (!(t is RectTransform row)) return;

        RectTransform viewport = scrollRect.viewport != null ? scrollRect.viewport : (RectTransform)scrollRect.transform;
        Bounds b = RectTransformUtility.CalculateRelativeRectTransformBounds(viewport, row);
        Rect v = viewport.rect;
        float shift = b.max.y > v.yMax ? b.max.y - v.yMax : b.min.y < v.yMin ? b.min.y - v.yMin : 0f;
        if (shift == 0f) return;
        scrollRect.StopMovement();
        listContent.anchoredPosition -= new Vector2(0f, shift);
    }
}
