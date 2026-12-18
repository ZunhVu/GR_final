using System.Collections.Generic;
using UnityEngine;
using UnityEngine.SceneManagement;
using UnityEngine.UI;

/// <summary>
/// All music and sound effects. It creates itself when the game starts (nothing to add to a scene) and stays across scenes,
/// so a sound that starts just before a scene change (e.g. finishing the character select) keeps playing.
///   Music:  one looping track per scene (menu, character select, battle).
///   Fight:  listens to the RoundManager and the fighters. It only reads them, so the fight (and the RL agents) are not affected.
///   Menus:  button code calls SoundManager.Play(SoundManager.Sfx.Button) etc.
///   Volume: MusicLevel / EffectsLevel (0 to 1, set by the pause menu's sliders, saved between sessions).
///   Pause:  SetPaused(true) lowers the music and pauses the fight sounds; menu sounds still play.
/// The sound files are in Assets/Resources/Sounds; the file for each sound and the volumes are below.
/// </summary>
public class SoundManager : MonoBehaviour
{
    public enum Sfx { Button, CharacterPick, SelectFinish, FollowUp, Block, Hit, Knockdown, CountdownHorn, MatchEndTuba }

    // ---- base volumes (0 to 1): change them here; the player's sliders scale them ----
    private const float MusicVolume = 0.4f;
    private const float SfxVolume = 0.9f;
    private const float CrowdVolume = 0.3f;   // the crowd at the end of a match plays low, in the background
    private const float PausedMusicFactor = 0.3f;   // the music while the game is paused: 30% of its volume

    // menu sounds go through their own source, which keeps playing while the game is paused
    private static readonly HashSet<Sfx> MenuSounds = new HashSet<Sfx> { Sfx.Button, Sfx.CharacterPick, Sfx.SelectFinish };

    // file name in Assets/Resources/Sounds (without the extension) for each sound
    private static readonly Dictionary<Sfx, string> SfxFiles = new Dictionary<Sfx, string>
    {
        { Sfx.Button, "new_button" },
        { Sfx.CharacterPick, "new_character_pick" },
        { Sfx.SelectFinish, "new_select_finish" },
        { Sfx.FollowUp, "new_shield_bash" },      // the follow-up is pressed (starts)
        { Sfx.Block, "final_block" },             // an attack is blocked
        { Sfx.Hit, "new_hit" },                   // an attack hits
        { Sfx.Knockdown, "new_knockdown" },       // a fighter is knocked down
        { Sfx.CountdownHorn, "new_starting_horn" },
        { Sfx.MatchEndTuba, "new_tuba" },
    };
    private const string CrowdFile = "win_crowd";

    // music for each scene (scene name → file); a scene not listed keeps the current music
    private static readonly Dictionary<string, string> SceneMusic = new Dictionary<string, string>
    {
        { "Menu", "menu_soundtrack" },
        { "CharacterSelect", "character_select_soundtrack" },
        { "FightingScene", "battle_soundtrack" },
    };

    private static SoundManager instance;
    private readonly Dictionary<string, AudioClip> clips = new Dictionary<string, AudioClip>();
    private AudioSource music, sfx, crowd;
    // Block and hit each have their own source: a new block (or hit) stops the one still ringing and starts again
    private AudioSource blockSource, hitSource;
    private AudioSource uiSource;

    // the fight being listened to
    private RoundManager round;
    private int[] lastAttackSerial = new int[0];

    // ---------- public ----------

    public static void Play(Sfx s)
    {
        if (instance != null) instance.PlayOneShot(s);
    }

    // The player's volume settings, 0 (silent) to 1 (full). Saved in PlayerPrefs, so they stay after the game is closed.
    public static float MusicLevel
    {
        get => Level("MusicVolume");
        set => SetLevel("MusicVolume", value);
    }

    public static float EffectsLevel
    {
        get => Level("EffectsVolume");
        set => SetLevel("EffectsVolume", value);
    }

    // Hooks a UI slider (0 to 1) to the music or effects volume: it starts at the saved value and sets it when moved.
    // Used by the pause menu and the main menu's options page, so both always show the same settings.
    public static void BindVolumeSlider(Slider slider, bool music)
    {
        if (slider == null) return;
        slider.minValue = 0f;
        slider.maxValue = 1f;
        slider.wholeNumbers = false;
        slider.SetValueWithoutNotify(music ? MusicLevel : EffectsLevel);
        if (music) slider.onValueChanged.AddListener(v => MusicLevel = v);
        else slider.onValueChanged.AddListener(v => EffectsLevel = v);
    }

    public static bool IsPaused { get; private set; }

    // Paused: the music plays quieter, and the fight sounds (hits, blocks, the crowd, the horn...) stop where they are
    // and go on from there when unpaused. Menu sounds (buttons) still play.
    public static void SetPaused(bool paused)
    {
        if (IsPaused == paused) return;
        IsPaused = paused;
        if (instance == null) return;
        foreach (AudioSource s in instance.FightSources())
        {
            if (paused) s.Pause();
            else s.UnPause();
        }
        instance.ApplyVolumes();
    }

    private static float Level(string key) => Mathf.Clamp01(PlayerPrefs.GetFloat(key, 1f));

    private static void SetLevel(string key, float value)
    {
        PlayerPrefs.SetFloat(key, Mathf.Clamp01(value));
        if (instance != null) instance.ApplyVolumes();
    }

    private IEnumerable<AudioSource> FightSources()
    {
        yield return sfx;
        yield return crowd;
        yield return blockSource;
        yield return hitSource;
    }

    private void ApplyVolumes()
    {
        float m = MusicLevel, e = EffectsLevel;
        music.volume = MusicVolume * m * (IsPaused ? PausedMusicFactor : 1f);
        sfx.volume = blockSource.volume = hitSource.volume = uiSource.volume = SfxVolume * e;
        crowd.volume = CrowdVolume * e;
    }

    // ---------- setup ----------

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    private static void CreateOnStart()
    {
        if (instance != null) return;
        var go = new GameObject("SoundManager");
        DontDestroyOnLoad(go);
        instance = go.AddComponent<SoundManager>();
    }

    private void Awake()
    {
        music = NewSource(true, MusicVolume);
        sfx = NewSource(false, SfxVolume);
        crowd = NewSource(false, CrowdVolume);
        blockSource = NewSource(false, SfxVolume);
        hitSource = NewSource(false, SfxVolume);
        uiSource = NewSource(false, SfxVolume);
        ApplyVolumes();
        SceneManager.sceneLoaded += OnSceneLoaded;
        OnSceneLoaded(SceneManager.GetActiveScene(), LoadSceneMode.Single);   // the first scene is already loaded
    }

    private void OnDestroy()
    {
        SceneManager.sceneLoaded -= OnSceneLoaded;
        Unhook();
    }

    private AudioSource NewSource(bool loop, float volume)
    {
        AudioSource s = gameObject.AddComponent<AudioSource>();
        s.loop = loop;
        s.volume = volume;
        s.playOnAwake = false;
        return s;
    }

    private void OnSceneLoaded(Scene scene, LoadSceneMode mode)
    {
        if (mode != LoadSceneMode.Single) return;
        SetPaused(false);   // a new scene never starts paused
        if (SceneMusic.TryGetValue(scene.name, out string track)) PlayMusic(track);
        crowd.Stop();   // the end-of-match crowd doesn't follow you out of the arena

        Unhook();
        round = FindAnyObjectByType<RoundManager>();
        if (round != null) Hook();
    }

    // ---------- the fight ----------

    private void Hook()
    {
        round.MatchStarted += OnMatchStarted;
        round.RoundStarted += OnRoundStarted;
        round.HitApplied += OnHitApplied;
        round.MatchEnded += OnMatchEnded;
        round.TickFinished += OnTick;
        lastAttackSerial = new int[round.FighterCount];
        for (int i = 0; i < lastAttackSerial.Length; i++) lastAttackSerial[i] = AttackSerialOf(i);
        // The first round's countdown may already have started (MatchSetup starts the match in Awake, before this)
        if (round.CurrentPhase == RoundManager.Phase.Intro) PlayOneShot(Sfx.CountdownHorn);
    }

    private void Unhook()
    {
        if (round == null) return;
        round.MatchStarted -= OnMatchStarted;
        round.RoundStarted -= OnRoundStarted;
        round.HitApplied -= OnHitApplied;
        round.MatchEnded -= OnMatchEnded;
        round.TickFinished -= OnTick;
        round = null;
    }

    private void OnMatchStarted() => crowd.Stop();   // Retry: the new match starts without the old crowd

    // The countdown ("ROUND n" / "FIGHT!") starts with every round; Training has no countdown
    private void OnRoundStarted(int roundNumber)
    {
        if (round.IntroTicks > 0 && !round.IsTrainingMode) PlayOneShot(Sfx.CountdownHorn);
    }

    private void OnHitApplied(BaseFighter.PendingHit h, BaseFighter.HitType type, int damage)
    {
        if (type == BaseFighter.HitType.Blocked) Restart(blockSource, SfxFiles[Sfx.Block]);
        else
        {
            Restart(hitSource, SfxFiles[Sfx.Hit]);
            if (h.target != null && h.target.IsKnockedDown) PlayOneShot(Sfx.Knockdown);   // this hit knocked them down
        }
    }

    private void OnMatchEnded(int winner)
    {
        PlayOneShot(Sfx.MatchEndTuba);
        AudioClip c = Clip(CrowdFile);
        if (c != null) { crowd.clip = c; crowd.Play(); }
    }

    // Every tick: a sound when the follow-up starts (other attacks are silent)
    private void OnTick()
    {
        int n = Mathf.Min(round.FighterCount, lastAttackSerial.Length);
        for (int i = 0; i < n; i++)
        {
            if (!(round.GetFighter(i) is Fighter f)) continue;
            if (f.AttackSerial != lastAttackSerial[i] && f.IsFollowUp) PlayOneShot(Sfx.FollowUp);
            lastAttackSerial[i] = f.AttackSerial;
        }
    }

    private int AttackSerialOf(int i) => round.GetFighter(i) is Fighter f ? f.AttackSerial : 0;

    // ---------- playing ----------

    private void PlayOneShot(Sfx s)
    {
        AudioClip c = SfxFiles.TryGetValue(s, out string file) ? Clip(file) : null;
        if (c != null) (MenuSounds.Contains(s) ? uiSource : sfx).PlayOneShot(c);
    }

    // Stops what this source is playing and starts the sound again from the beginning
    private void Restart(AudioSource source, string file)
    {
        AudioClip c = Clip(file);
        if (c == null) return;
        source.Stop();
        source.clip = c;
        source.Play();
    }

    private void PlayMusic(string file)
    {
        AudioClip c = Clip(file);
        if (c == null || (music.clip == c && music.isPlaying)) return;   // already playing: keep going
        music.clip = c;
        music.Play();
    }

    private AudioClip Clip(string file)
    {
        if (clips.TryGetValue(file, out AudioClip c)) return c;
        c = Resources.Load<AudioClip>("Sounds/" + file);
        if (c == null) Debug.LogWarning("SoundManager: no sound file Assets/Resources/Sounds/" + file);
        clips[file] = c;   // remember misses too, so the warning shows once
        return c;
    }
}
