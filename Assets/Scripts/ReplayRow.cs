using TMPro;
using UnityEngine;
using UnityEngine.UI;

// One line of the Replays list: when the match was played, the characters, who controlled them, the result,
// and the Watch / Delete buttons. Put it on the row template and drag its texts and buttons in.
// ReplayMenu makes one copy of the template per saved match and fills it in. Every text is optional.
public class ReplayRow : MonoBehaviour
{
    public TMP_Text dateText;          // "2026-12-17 14:03"
    public TMP_Text charactersText;    // "Myrmillo vs Myrmillo"
    public TMP_Text controllersText;   // "Player vs PPO agent"
    [Tooltip("Optional: \"P1 WINS 2 - 1\", \"Unfinished (quit)\", plus a note if the match may not replay the same")]
    public TMP_Text resultText;
    public Button watchButton;
    public Button deleteButton;

    public string Path { get; set; }   // the log file this row shows
}
