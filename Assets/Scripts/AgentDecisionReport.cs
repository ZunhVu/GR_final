using System;
using System.Globalization;
using System.IO;
using System.Text;
using UnityEngine;

// What a NeuralOpponent was thinking during one match: the softmax probabilities of every decision, printed as a
// summary to the Console when the match ends and saved decision by decision to a CSV file.
//
// Probabilities per branch (move: stay / forward / back, crouch: no / yes, attack: none / attack / follow-up):
//   PPO  the softmax of the actor's logits, per branch, with the follow-up at 0 when unavailable. This is exactly the
//        distribution it samples its action from.
//   DQN  the softmax of the 18 Q values divided by a temperature, summed per branch (an unavailable follow-up counted
//        as "no attack", which is how it is played). DQN does not sample: it always plays the highest Q value. Its
//        Q values are very close together (often within 0.01), so a plain softmax (temperature 1) would show almost
//        1/18 for everything; the default temperature 0.01 makes the differences visible. The CSV has the raw Q values.
//
// The summary splits the decisions by situation, so you can see what the agent does when, for example, the opponent
// is attacking or recovering.
public class AgentDecisionReport
{
    public const int Branches = 8;   // 3 move + 2 crouch + 3 attack
    private const int SituationCount = 5;
    private static readonly string[] SituationNames =
        { "out of reach", "in reach", "opponent attacking", "opponent vulnerable", "my follow-up ready" };

    // one row per decision, written to the CSV
    private readonly StringBuilder csv = new StringBuilder();
    private readonly string label;          // e.g. "PPO agent (P2, fighter_ppo)"
    private readonly string fileTag;        // e.g. "P2_PPO_fighter_ppo"
    private readonly bool isDqn;
    private readonly float temperature;

    // sums per situation: probabilities, chosen options, top-choice confidence
    private readonly double[,] probSum = new double[SituationCount + 1, Branches];   // last row = all decisions
    private readonly int[,] chosen = new int[SituationCount + 1, Branches];
    private readonly double[] confidenceSum = new double[SituationCount + 1];
    private readonly int[] count = new int[SituationCount + 1];
    private int followUpReady;
    private double qGapSum;   // DQN: highest Q - second highest

    public int Decisions => count[SituationCount];

    public AgentDecisionReport(string label, string fileTag, bool isDqn, float dqnTemperature)
    {
        this.label = label;
        this.fileTag = fileTag;
        this.isDqn = isDqn;
        temperature = Mathf.Max(1e-4f, dqnTemperature);
        int outputs = isDqn ? 18 : 8;
        csv.Append("decision,round,match_tick,time_left,situation,follow_up_ready,move,crouch,attack,")
           .Append("p_stay,p_forward,p_back,p_stand,p_crouch,p_none,p_attack,p_follow_up");
        for (int i = 0; i < outputs; i++) csv.Append(isDqn ? ",q" : ",logit").Append(i);
        csv.Append('\n');
    }

    // The situation of a decision, from the agent's side (checked in this order)
    public static int Situation(Fighter self, Fighter opponent)
    {
        if (self.FollowUpAvailable) return 4;
        var oppPhase = opponent.CurrentAttackPhase;
        if (oppPhase == BaseFighter.AttackPhase.Startup || oppPhase == BaseFighter.AttackPhase.Active) return 2;
        if (oppPhase == BaseFighter.AttackPhase.Recovery || opponent.IsHitstun || opponent.IsBlockstun ||
            opponent.IsKnockedDown) return 3;
        if (self.AttackWouldReach(0) || self.AttackWouldReach(0, true)) return 1;
        return 0;
    }

    // The 8 branch probabilities of one decision. output = 8 logits (PPO) or 18 Q values (DQN).
    public float[] Probabilities(float[] output, bool followUpOk)
    {
        var p = new float[Branches];
        if (!isDqn)
        {
            Softmax(output, 0, 3, true, p);
            Softmax(output, 3, 2, true, p);
            Softmax(output, 5, 3, followUpOk, p);
            return p;
        }
        float max = float.NegativeInfinity;
        for (int a = 0; a < output.Length; a++) max = Mathf.Max(max, output[a]);
        double sum = 0;
        var w = new double[output.Length];
        for (int a = 0; a < output.Length; a++) sum += w[a] = Math.Exp((output[a] - max) / temperature);
        for (int a = 0; a < output.Length; a++)
        {
            float pa = (float)(w[a] / sum);
            int move = a / 6, crouch = (a / 3) % 2, attack = a % 3;
            if (attack == 2 && !followUpOk) attack = 0;   // played as "no attack"
            p[move] += pa;
            p[3 + crouch] += pa;
            p[5 + attack] += pa;
        }
        return p;
    }

    public void Add(int round, int matchTick, int timeLeft, int situation, bool followUpOk, float[] output,
                    float[] p, int move, int crouch, int attack)
    {
        for (int row = 0; row < 2; row++)
        {
            int s = row == 0 ? situation : SituationCount;
            for (int i = 0; i < Branches; i++) probSum[s, i] += p[i];
            chosen[s, move]++;
            chosen[s, 3 + crouch]++;
            chosen[s, 5 + attack]++;
            confidenceSum[s] += (Max(p, 0, 3) + Max(p, 3, 2) + Max(p, 5, 3)) / 3.0;
            count[s]++;
        }
        if (followUpOk) followUpReady++;
        if (isDqn)
        {
            float best = float.NegativeInfinity, second = float.NegativeInfinity;
            foreach (float q in output)
            {
                if (q > best) { second = best; best = q; }
                else if (q > second) second = q;
            }
            qGapSum += best - second;
        }

        var c = CultureInfo.InvariantCulture;
        csv.Append(Decisions).Append(',').Append(round).Append(',').Append(matchTick).Append(',').Append(timeLeft)
           .Append(',').Append(SituationNames[situation]).Append(',').Append(followUpOk ? 1 : 0)
           .Append(',').Append(MoveName(move)).Append(',').Append(crouch == 1 ? "crouch" : "stand")
           .Append(',').Append(AttackName(attack));
        foreach (float v in p) csv.Append(',').Append(v.ToString("0.0000", c));
        foreach (float v in output) csv.Append(',').Append(v.ToString("0.00000", c));
        csv.Append('\n');
    }

    // The Console summary
    public string Summary(string result)
    {
        var sb = new StringBuilder();
        sb.Append($"{label}: action probabilities (softmax) over the match. {Decisions} decisions. {result}\n");
        if (isDqn)
            sb.Append($"DQN always plays the highest Q value; these are softmax(Q / {temperature:0.###}). " +
                      $"Mean gap between its best and second-best Q: {(Decisions > 0 ? qGapSum / Decisions : 0):0.0000}\n");
        else
            sb.Append("PPO samples its action from these probabilities.\n");
        sb.Append("situation (decisions) | move: stay / forward / back | crouch: no / yes | " +
                  "attack: none / attack / follow-up | confidence\n");
        for (int s = SituationCount; s >= 0; s--)
        {
            if (count[s] == 0) continue;
            string name = s == SituationCount ? "ALL" : SituationNames[s];
            double n = count[s];
            sb.Append($"{name} ({count[s]}) | {Pct(probSum[s, 0] / n)} {Pct(probSum[s, 1] / n)} {Pct(probSum[s, 2] / n)} | " +
                      $"{Pct(probSum[s, 3] / n)} {Pct(probSum[s, 4] / n)} | " +
                      $"{Pct(probSum[s, 5] / n)} {Pct(probSum[s, 6] / n)} {Pct(probSum[s, 7] / n)} | " +
                      $"{confidenceSum[s] / n:0.00}\n");
        }
        int all = SituationCount;
        double d = Math.Max(1, count[all]);
        sb.Append($"actually chosen | {Pct(chosen[all, 0] / d)} {Pct(chosen[all, 1] / d)} {Pct(chosen[all, 2] / d)} | " +
                  $"{Pct(chosen[all, 3] / d)} {Pct(chosen[all, 4] / d)} | " +
                  $"{Pct(chosen[all, 5] / d)} {Pct(chosen[all, 6] / d)} {Pct(chosen[all, 7] / d)} |\n");
        sb.Append($"Follow-up available in {Pct(followUpReady / d)} of decisions. " +
                  "Confidence = the average probability of the top choice per branch (1 = always sure).");
        return sb.ToString();
    }

    // Writes the CSV; returns its path (null if it failed)
    public string Save(string folder)
    {
        try
        {
            Directory.CreateDirectory(folder);
            string path = Path.Combine(folder, $"{DateTime.Now:yyyyMMdd_HHmmss}_{fileTag}.csv");
            for (int n = 2; File.Exists(path); n++)
                path = Path.Combine(folder, $"{DateTime.Now:yyyyMMdd_HHmmss}_{fileTag}_{n}.csv");
            File.WriteAllText(path, csv.ToString(), Encoding.UTF8);
            return path;
        }
        catch (Exception e)
        {
            Debug.LogError("AgentDecisionReport: couldn't save the decision log: " + e.Message);
            return null;
        }
    }

    // ---------- helpers ----------

    private static void Softmax(float[] logits, int start, int n, bool lastAllowed, float[] p)
    {
        int m = lastAllowed ? n : n - 1;
        float max = float.NegativeInfinity;
        for (int i = 0; i < m; i++) max = Mathf.Max(max, logits[start + i]);
        double sum = 0;
        for (int i = 0; i < m; i++) sum += Math.Exp(logits[start + i] - max);
        for (int i = 0; i < n; i++) p[start + i] = i < m ? (float)(Math.Exp(logits[start + i] - max) / sum) : 0f;
    }

    private static float Max(float[] v, int start, int n)
    {
        float m = v[start];
        for (int i = start + 1; i < start + n; i++) m = Mathf.Max(m, v[i]);
        return m;
    }

    private static string Pct(double v) => $"{v * 100:0}%";
    private static string MoveName(int m) => m == 1 ? "forward" : m == 2 ? "back" : "stay";
    private static string AttackName(int a) => a == 1 ? "attack" : a == 2 ? "follow_up" : "none";
}
