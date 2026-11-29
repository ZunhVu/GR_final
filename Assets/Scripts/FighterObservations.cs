using System.Collections.Generic;
using UnityEngine;

// The RL agent's observations: 47 numbers seen from one fighter's side (+ = toward the opponent).
// One copy of this code serves FighterAgent (ML-Agents) and NeuralOpponent (the trained PPO / DQN networks in the
// game); rl/fightenv/env.py builds the same numbers in Python, which is what the networks were trained on.
//
//   general (3)      time left, own health, opponent health
//   distances (5)    distance, wall behind each fighter, "would my stab / low stab reach right now"
//   per fighter (14) can act, crouching, hitstun, blockstun, knocked down, stun left, attack phase (3),
//                    attack type (3), attack ticks left, walking toward / away      (own fighter, then the opponent)
//   follow-up (4)    available, after a block, ticks left, opponent's follow-up available
//   profile (7)      OpponentProfile rates (0 when not observed)
public static class FighterObservations
{
    public const int PerFighter = 14;
    public const int Size = 3 + 5 + 2 * PerFighter + 4 + OpponentProfile.Count;   // 47

    // Appends the observations to 'o'. followUpAllowed = false for an agent that may not use the follow-up (One Move)
    public static void Collect(List<float> o, Fighter self, Fighter opponent, RoundManager roundManager,
                               OpponentProfile profile, bool followUpAllowed, bool observeProfile)
    {
        float dx = opponent.transform.position.x - self.transform.position.x;
        float toward = dx > 0f ? 1f : dx < 0f ? -1f : (self.FacingRight ? 1f : -1f);
        float stageWidth = 4f, minX = -2f, maxX = 2f;
        if (self.TryGetStage(out float lo, out float hi) && hi > lo) { minX = lo; maxX = hi; stageWidth = hi - lo; }

        // general (3)
        o.Add(roundManager != null && roundManager.RoundTicks > 0 ? roundManager.TimerTicksLeft / (float)roundManager.RoundTicks : 0f);
        o.Add(HealthFraction(self));
        o.Add(HealthFraction(opponent));

        // distances (5)
        o.Add(Mathf.Clamp01(Mathf.Abs(dx) / stageWidth));
        o.Add(Mathf.Clamp01(WallBehind(self.transform.position.x, toward, minX, maxX) / stageWidth));
        o.Add(Mathf.Clamp01(WallBehind(opponent.transform.position.x, -toward, minX, maxX) / stageWidth));
        o.Add(self.AttackWouldReach(0) ? 1f : 0f);         // would my stab hit right now?
        o.Add(self.AttackWouldReach(0, true) ? 1f : 0f);   // would my low stab hit right now?

        // both fighters (2 x 14)
        AddFighter(o, self, toward);
        AddFighter(o, opponent, -toward);

        // follow-up (4)
        int window = self.Data != null ? Mathf.Max(1, self.Data.followUpWindowTicks) : 8;
        o.Add(self.FollowUpAvailable && followUpAllowed ? 1f : 0f);
        o.Add(self.FollowUpAfterBlock ? 1f : 0f);
        o.Add(self.FollowUpTicksLeft / (float)window);
        o.Add(opponent.FollowUpAvailable ? 1f : 0f);

        // the opponent's habits (7)
        profile.Write(o, observeProfile);
    }

    // 14 numbers about one fighter. 'forward' = the direction from this fighter toward the other one
    private static void AddFighter(List<float> o, Fighter f, float forward)
    {
        o.Add(f.CanAct ? 1f : 0f);
        o.Add(f.IsCrouching ? 1f : 0f);
        o.Add(f.IsHitstun ? 1f : 0f);
        o.Add(f.IsBlockstun ? 1f : 0f);
        o.Add(f.IsKnockedDown ? 1f : 0f);
        o.Add(Mathf.Clamp01(f.StunTicksLeft / 60f));   // stun or knockdown ticks left

        BaseFighter.AttackPhase phase = f.CurrentAttackPhase;
        o.Add(phase == BaseFighter.AttackPhase.Startup ? 1f : 0f);
        o.Add(phase == BaseFighter.AttackPhase.Active ? 1f : 0f);
        o.Add(phase == BaseFighter.AttackPhase.Recovery ? 1f : 0f);

        bool attacking = f.IsAttacking;
        o.Add(attacking && !f.IsFollowUp && !f.IsCrouching ? 1f : 0f);   // a standing attack (stab)
        o.Add(attacking && !f.IsFollowUp && f.IsCrouching ? 1f : 0f);    // a crouching attack (low stab)
        o.Add(attacking && f.IsFollowUp ? 1f : 0f);                      // the follow-up
        o.Add(Mathf.Clamp01(f.RecoveryTicksLeft / 40f));                 // ticks until its attack is over

        // walking toward (+1) or away from (-1) the other fighter
        float vx = f.MoveDirRelative * (f.FacingRight ? 1f : -1f);   // screen direction
        o.Add(Mathf.Clamp(vx * forward, -1f, 1f));
    }

    private static float HealthFraction(BaseFighter f) =>
        f.FighterHealth != null && f.FighterHealth.Max > 0 ? f.FighterHealth.Current / (float)f.FighterHealth.Max : 0f;

    // Distance from x to the wall on its back side ('forward' points toward the other fighter)
    private static float WallBehind(float x, float forward, float minX, float maxX) => forward > 0f ? x - minX : maxX - x;
}
