using UnityEngine;

public class Health : MonoBehaviour
{
    [SerializeField] private int maxHealth = 100;

    public int Current { get; private set; }
    public int Max => maxHealth;
    public bool IsKO => Current <= 0;

    private void Awake() => Current = maxHealth;

    public void TakeDamage(int amount)
    {
        if (IsKO) return;
        Current = Mathf.Max(0, Current - amount);
        GameLog.Info(name + " health: " + Current);
    }

    public void ResetHealth() => Current = maxHealth;

    // Used when a character is spawned: its CharacterData decides the max
    public void SetMax(int max)
    {
        maxHealth = Mathf.Max(1, max);
        Current = maxHealth;
    }
}