using TMPro;
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.Serialization;
using UnityEngine.UI;

/// <summary>
/// A frame meter for Training mode: two rows of cells, P1 on top and P2 below, one cell per tick (1/60 s), coloured by
/// what each fighter did on that tick (startup, active, recovery, hitstun, blockstun, knockdown, free).
/// It starts when either fighter is busy, runs while either one is, and stops (and stays on screen) once both are
/// free, so the last exchange can be read. Each time both fighters can act again after an exchange it shows every
/// player's frame advantage: how many ticks earlier (+) or later (-) that player could act than the other.
///
/// The cells are drawn by this script into a small texture (no art needed): show it with a RawImage.
/// Setup: on FightingCanvas, add a RawImage (UI > Raw Image) where you want the meter, and a TMP text for each player's
/// advantage (next to that player's row). Put this script on FightingCanvas (not on the RawImage: hiding the meter
/// would then stop the script) and drag them in. Size the RawImage yourself, or right-click this component >
/// "Match RawImage size to the cells (x2)" for a pixel-exact size (642 x 40 with the default 80 cells).
/// F1 shows or hides the meter. By default it is only shown in Training mode.
/// </summary>
public class FrameMeter : MonoBehaviour
{
    private enum Cell : byte { Empty, Free, Startup, Active, Recovery, Hitstun, Blockstun, Knockdown }

    [SerializeField] private RoundManager roundManager;

    [Header("where it is drawn (you place and size these)")]
    [Tooltip("Shows the two rows of cells")]
    [SerializeField] private RawImage meterImage;
    [Tooltip("P1's frame advantage after the last exchange, e.g. \"+3\" or \"-2\"")]
    [SerializeField] private TMP_Text p1AdvantageText;
    [Tooltip("P2's frame advantage after the last exchange")]
    [SerializeField] private TMP_Text p2AdvantageText;
    [Tooltip("Optional: the frame data of P1's last attack, written with Info Format below")]
    [FormerlySerializedAs("infoText")]
    [SerializeField] private TMP_Text p1InfoText;
    [Tooltip("Optional: the same for P2's last attack (the dummy or the opponent)")]
    [SerializeField] private TMP_Text p2InfoText;
    [Tooltip("{0} = startup, {1} = active, {2} = recovery (in ticks, from the attack's data)")]
    [SerializeField] private string infoFormat = "startup: {0}  active: {1}  recovery: {2}";

    [Header("when it shows")]
    [SerializeField] private bool showInTraining = true;
    [SerializeField] private bool showInVersus = false;
    [Tooltip("Shows / hides the meter during the fight")]
    [SerializeField] private Key toggleKey = Key.F1;

    [Header("cells (texture pixels; the RawImage scales the whole texture)")]
    [Tooltip("Ticks shown at once; a longer exchange scrolls (the newest ticks stay on screen)")]
    [SerializeField, Min(10)] private int maxCells = 80;
    [SerializeField, Min(1)] private int cellWidth = 3;
    [SerializeField, Min(1)] private int cellHeight = 8;
    [Tooltip("Space between cells and around the meter")]
    [SerializeField, Min(0)] private int gap = 1;
    [Tooltip("Space between the P1 and P2 rows")]
    [SerializeField, Min(0)] private int rowGap = 2;

    [Header("colours")]
    [SerializeField] private Color backgroundColor = new Color(0.05f, 0.05f, 0.07f, 0.85f);
    [SerializeField] private Color emptyColor = new Color(0.16f, 0.16f, 0.18f, 1f);
    [SerializeField] private Color freeColor = new Color(0.32f, 0.32f, 0.36f, 1f);
    [SerializeField] private Color startupColor = new Color(0.24f, 0.77f, 0.42f, 1f);
    [SerializeField] private Color activeColor = new Color(0.91f, 0.28f, 0.31f, 1f);
    [SerializeField] private Color recoveryColor = new Color(0.23f, 0.49f, 0.91f, 1f);
    [SerializeField] private Color hitstunColor = new Color(0.95f, 0.76f, 0.31f, 1f);
    [SerializeField] private Color blockstunColor = new Color(0.72f, 0.62f, 0.95f, 1f);
    [SerializeField] private Color knockdownColor = new Color(0.55f, 0.45f, 0.35f, 1f);

    [Header("advantage text colours")]
    [SerializeField] private Color plusColor = new Color(0.45f, 0.9f, 0.55f, 1f);
    [SerializeField] private Color minusColor = new Color(0.95f, 0.4f, 0.4f, 1f);
    [SerializeField] private Color evenColor = Color.white;

    private readonly Cell[][] cells = { null, null };   // per player: a ring of the last maxCells ticks
    private int count;                                    // cells recorded in this exchange (can exceed maxCells)
    private bool recording;

    private readonly bool[] couldAct = { true, true };    // at the start of the current tick
    private readonly bool[] wasBusy = new bool[2];        // busy at some point in this exchange
    private readonly int[] freeSince = { -1, -1 };        // tick it could act again after its last busy stretch
    private readonly int[] lastSerial = new int[2];
    private readonly Cell[] lastStun = { Cell.Hitstun, Cell.Hitstun };   // for the last tick of a stun

    private Texture2D texture;
    private Color32[] pixels;
    private bool dirty, visible, allowed;

    // ---------- setup ----------

    private void Awake()
    {
        if (roundManager == null) roundManager = FindAnyObjectByType<RoundManager>();
        if (meterImage != null && meterImage.gameObject == gameObject)
            Debug.LogWarning("FrameMeter: put this script on the Canvas, not on the RawImage (hiding it would stop the script)");
        BuildTexture();
        Clear();
    }

    private void Start()
    {
        // MatchSetup sets the mode in its Awake
        allowed = roundManager != null && (roundManager.IsTrainingMode ? showInTraining : showInVersus);
        SetVisible(allowed);
    }

    private void OnEnable()
    {
        if (roundManager == null) return;
        roundManager.BeforeTick += OnBeforeTick;
        roundManager.TickFinished += OnTickFinished;
        roundManager.RoundStarted += OnRoundStarted;
    }

    private void OnDisable()
    {
        if (roundManager == null) return;
        roundManager.BeforeTick -= OnBeforeTick;
        roundManager.TickFinished -= OnTickFinished;
        roundManager.RoundStarted -= OnRoundStarted;
    }

    private void OnDestroy()
    {
        if (texture != null) Destroy(texture);
    }

    private void Update()
    {
        // F1 always works in Training (or wherever showInVersus allows it), so it can be brought back after hiding
        if (Keyboard.current != null && Keyboard.current[toggleKey].wasPressedThisFrame &&
            roundManager != null && (roundManager.IsTrainingMode || showInVersus))
            SetVisible(!visible);
        if (dirty && visible) Redraw();
    }

    private void SetVisible(bool on)
    {
        visible = on;
        if (meterImage != null) meterImage.gameObject.SetActive(on);
        if (p1AdvantageText != null) p1AdvantageText.gameObject.SetActive(on);
        if (p2AdvantageText != null) p2AdvantageText.gameObject.SetActive(on);
        if (p1InfoText != null) p1InfoText.gameObject.SetActive(on);
        if (p2InfoText != null) p2InfoText.gameObject.SetActive(on);
        if (on) dirty = true;
    }

    // ---------- reading the fight ----------

    private void OnRoundStarted(int round) => Clear();   // new round, or R

    // At the start of a tick: can each fighter act (start an attack) on this tick?
    private void OnBeforeTick()
    {
        for (int i = 0; i < 2; i++)
        {
            BaseFighter f = roundManager.GetFighter(i);
            couldAct[i] = f == null || (f.CanAct && f.RecoveryTicksLeft <= 0);
        }
    }

    // After the tick: what each fighter did on it
    private void OnTickFinished()
    {
        int tick = roundManager.MatchTick;
        Cell c0 = CellOf(0), c1 = CellOf(1);
        bool busy0 = c0 != Cell.Free, busy1 = c1 != Cell.Free;

        if (!recording)
        {
            if (!busy0 && !busy1) return;
            StartExchange();
        }

        Add(c0, c1);
        UpdateAdvantage(tick);

        if (!busy0 && !busy1) recording = false;   // both free: the meter stops and stays on screen
    }

    private Cell CellOf(int i)
    {
        BaseFighter f = roundManager.GetFighter(i);
        if (f == null) return Cell.Empty;

        // An attack shows its phase (it can start on a tick the fighter was free)
        switch (f.CurrentAttackPhase)
        {
            case BaseFighter.AttackPhase.Startup: NoteAttack(i, f); return Cell.Startup;
            case BaseFighter.AttackPhase.Active: NoteAttack(i, f); return Cell.Active;
            case BaseFighter.AttackPhase.Recovery: return Cell.Recovery;
        }
        // Stunned (from the tick it was hit), knocked down, or the last tick of a stun that just ran out
        Cell stun = f.IsKnockedDown ? Cell.Knockdown : f.IsHitstun ? Cell.Hitstun : f.IsBlockstun ? Cell.Blockstun : Cell.Free;
        if (stun != Cell.Free) { lastStun[i] = stun; return stun; }
        return couldAct[i] ? Cell.Free : lastStun[i];
    }

    // An attack's frame data, once when it starts
    private void NoteAttack(int i, BaseFighter f)
    {
        if (!(f is Fighter fighter) || fighter.CurrentAttack == null || fighter.AttackSerial == lastSerial[i]) return;
        lastSerial[i] = fighter.AttackSerial;
        TMP_Text t = i == 0 ? p1InfoText : p2InfoText;   // each player's own text
        if (t == null) return;
        AttackData a = fighter.CurrentAttack;
        t.text = string.Format(infoFormat, a.startupTicks, a.activeTicks, a.recoveryTicks);
    }

    // Frame advantage, from the first tick each fighter can act (start an attack) again. When both can act and at least
    // one just became able to, after both were busy in this exchange:
    // a player's advantage = the tick the other could act again - the tick this one could (+ = free first).
    // This also works in pressure: an attack started on the very first free tick still counts from that tick.
    private void UpdateAdvantage(int tick)
    {
        bool justFree = false;
        for (int i = 0; i < 2; i++)
        {
            if (!couldAct[i]) { wasBusy[i] = true; freeSince[i] = -1; }
            else if (freeSince[i] < 0) { freeSince[i] = tick; justFree = true; }
        }
        if (!justFree || !couldAct[0] || !couldAct[1] || !wasBusy[0] || !wasBusy[1]) return;
        ShowAdvantage(0, freeSince[1] - freeSince[0]);
        ShowAdvantage(1, freeSince[0] - freeSince[1]);
        // measured: the next number needs both to be busy again (in a blockstring, the next attack that connects)
        wasBusy[0] = wasBusy[1] = false;
    }

    private void ShowAdvantage(int player, int adv)
    {
        TMP_Text t = player == 0 ? p1AdvantageText : p2AdvantageText;
        if (t == null) return;
        t.text = adv > 0 ? "+" + adv : adv.ToString();   // "-3" with a plain minus (pixel fonts often lack the - sign)
        t.color = adv > 0 ? plusColor : adv < 0 ? minusColor : evenColor;
    }

    // ---------- the cells ----------

    private void StartExchange()
    {
        Clear();
        recording = true;
        for (int i = 0; i < 2; i++)
        {
            wasBusy[i] = false;
            freeSince[i] = -1;
        }
        // a new exchange: the old numbers go (a whiff, where only one side is busy, shows none)
        if (p1AdvantageText != null) p1AdvantageText.text = "";
        if (p2AdvantageText != null) p2AdvantageText.text = "";
    }

    private void Clear()
    {
        for (int i = 0; i < 2; i++)
        {
            if (cells[i] == null || cells[i].Length != maxCells) cells[i] = new Cell[maxCells];
            System.Array.Clear(cells[i], 0, maxCells);
        }
        count = 0;
        recording = false;
        dirty = true;
    }

    private void Add(Cell c0, Cell c1)
    {
        cells[0][count % maxCells] = c0;
        cells[1][count % maxCells] = c1;
        count++;
        dirty = true;
    }

    // ---------- drawing ----------

    private int TextureWidth => gap + maxCells * (cellWidth + gap);
    private int TextureHeight => gap * 2 + cellHeight * 2 + rowGap;

    private void BuildTexture()
    {
        if (texture != null) Destroy(texture);
        texture = new Texture2D(TextureWidth, TextureHeight, TextureFormat.RGBA32, false)
        {
            filterMode = FilterMode.Point,   // sharp pixels at any size
            wrapMode = TextureWrapMode.Clamp,
            name = "FrameMeter",
        };
        pixels = new Color32[TextureWidth * TextureHeight];
        if (meterImage != null) meterImage.texture = texture;
    }

    private void Redraw()
    {
        dirty = false;
        if (texture == null) return;
        Color32 bg = backgroundColor;
        for (int p = 0; p < pixels.Length; p++) pixels[p] = bg;

        int shown = Mathf.Min(count, maxCells);
        int first = count - shown;   // the oldest tick still on screen
        for (int row = 0; row < 2; row++)
        {
            // P1 is the top row (texture y grows upward)
            int y0 = row == 0 ? gap + cellHeight + rowGap : gap;
            for (int x = 0; x < maxCells; x++)
            {
                Cell c = x < shown ? cells[row][(first + x) % maxCells] : Cell.Empty;
                FillCell(gap + x * (cellWidth + gap), y0, ColorOf(c));
            }
        }
        texture.SetPixels32(pixels);
        texture.Apply(false);
    }

    private void FillCell(int x0, int y0, Color32 color)
    {
        int w = TextureWidth;
        for (int y = y0; y < y0 + cellHeight; y++)
            for (int x = x0; x < x0 + cellWidth; x++)
                pixels[y * w + x] = color;
    }

    private Color ColorOf(Cell c)
    {
        switch (c)
        {
            case Cell.Free: return freeColor;
            case Cell.Startup: return startupColor;
            case Cell.Active: return activeColor;
            case Cell.Recovery: return recoveryColor;
            case Cell.Hitstun: return hitstunColor;
            case Cell.Blockstun: return blockstunColor;
            case Cell.Knockdown: return knockdownColor;
            default: return emptyColor;
        }
    }

    // Right-click the component > one of these: the RawImage gets the texture's size times a whole number, so every
    // cell has the same number of screen pixels. With the default 80 cells: x2 = 642 x 40, which fits the Canvas
    // Scaler's 800 x 600 reference; x3 = 963 x 60 is wider than that (use fewer cells for x3)
    [ContextMenu("Match RawImage size to the cells (x2)")]
    private void MatchSize2() => MatchSize(2);

    [ContextMenu("Match RawImage size to the cells (x3)")]
    private void MatchSize3() => MatchSize(3);

    private void MatchSize(int scale)
    {
        if (meterImage == null) { Debug.LogWarning("FrameMeter: drag the RawImage into Meter Image first"); return; }
        meterImage.rectTransform.SetSizeWithCurrentAnchors(RectTransform.Axis.Horizontal, TextureWidth * scale);
        meterImage.rectTransform.SetSizeWithCurrentAnchors(RectTransform.Axis.Vertical, TextureHeight * scale);
    }
}
