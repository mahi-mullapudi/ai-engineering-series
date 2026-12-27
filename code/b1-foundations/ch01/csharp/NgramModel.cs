#:property PublishAot=false
// Character-level bigram and trigram language model.
// No dependencies. Exact parity with the Python version.
using System;
using System.Collections.Generic;
using System.Linq;

// Portable PRNG (mulberry32) — same sequence in Python, TypeScript, C#.
static double Mulberry32(uint[] state)
{
    state[0] += 0x6D2B79F5;
    uint t = state[0];
    t = (t ^ (t >> 15)) * (t | 1);
    t ^= (t ^ (t >> 7)) * (t | 61);
    t ^= t >> 14;
    return t / (double)0x100000000;
}

// region: train
const string Corpus =
    "the cat sat on the mat and the dog sat on the log " +
    "the cat and the dog ran to the end of the road";

static Dictionary<string, Dictionary<char, int>> BuildNgramCounts(string text, int n)
{
    var counts = new Dictionary<string, Dictionary<char, int>>();
    for (int i = 0; i <= text.Length - n; i++)
    {
        string context = text.Substring(i, n - 1);
        char ch = text[i + n - 1];
        if (!counts.ContainsKey(context))
            counts[context] = new Dictionary<char, int>();
        if (!counts[context].ContainsKey(ch))
            counts[context][ch] = 0;
        counts[context][ch]++;
    }
    return counts;
}

static Dictionary<string, Dictionary<char, double>> CountsToProbs(
    Dictionary<string, Dictionary<char, int>> counts)
{
    var probs = new Dictionary<string, Dictionary<char, double>>();
    foreach (var (context, counter) in counts)
    {
        double total = counter.Values.Sum();
        probs[context] = counter.ToDictionary(kv => kv.Key, kv => kv.Value / total);
    }
    return probs;
}
// endregion: train

// region: perplexity
static double Perplexity(string text, Dictionary<string, Dictionary<char, double>> probs, int n)
{
    double logProbSum = 0;
    int count = 0;
    for (int i = 0; i <= text.Length - n; i++)
    {
        string context = text.Substring(i, n - 1);
        char ch = text[i + n - 1];
        if (!probs.TryGetValue(context, out var dist) ||
            !dist.TryGetValue(ch, out double p) || p == 0.0)
            return double.PositiveInfinity;
        logProbSum += Math.Log2(p);
        count++;
    }
    if (count == 0) return double.PositiveInfinity;
    return Math.Pow(2.0, -logProbSum / count);
}
// endregion: perplexity

// region: sample
static string Sample(Dictionary<string, Dictionary<char, double>> probs, int n, int length, int seed)
{
    var state = new uint[] { (uint)seed };
    var contexts = probs.Keys.OrderBy(k => k, StringComparer.Ordinal).ToList();
    if (contexts.Count == 0) return "";
    string context = contexts[(int)(Mulberry32(state) * contexts.Count)];
    var output = new List<char>(context.ToCharArray());
    for (int i = 0; i < length; i++)
    {
        if (!probs.ContainsKey(context))
            break;
        var dist = probs[context];
        var chars = dist.Keys.OrderBy(c => c).ToList();
        var weights = chars.Select(c => dist[c]).ToList();
        double r = Mulberry32(state);
        double cumulative = 0;
        char chosen = chars[^1];
        for (int j = 0; j < chars.Count; j++)
        {
            cumulative += weights[j];
            if (r < cumulative) { chosen = chars[j]; break; }
        }
        output.Add(chosen);
        context = n > 2 ? context[1..] + chosen : chosen.ToString();
    }
    return new string(output.ToArray());
}
// endregion: sample

static void RunTests()
{
    // Test: bigram counts sum correctly
    var counts2 = BuildNgramCounts(Corpus, 2);
    int total2 = counts2.Values.SelectMany(c => c.Values).Sum();
    if (total2 != Corpus.Length - 1)
        throw new Exception($"bigram count mismatch: {total2} != {Corpus.Length - 1}");

    // Test: probs sum to one
    var probs2 = CountsToProbs(counts2);
    foreach (var (ctx, dist) in probs2)
    {
        double sum = dist.Values.Sum();
        if (Math.Abs(sum - 1.0) > 1e-9)
            throw new Exception($"context '{ctx}' sums to {sum}");
    }

    // Test: perplexity is finite and above one
    double ppl2 = Perplexity(Corpus, probs2, 2);
    if (ppl2 <= 1.0 || ppl2 > 1000.0)
        throw new Exception($"bigram ppl out of range: {ppl2}");

    // Test: trigram ppl < bigram ppl
    var probs3 = CountsToProbs(BuildNgramCounts(Corpus, 3));
    double ppl3 = Perplexity(Corpus, probs3, 3);
    if (ppl3 >= ppl2)
        throw new Exception($"trigram ppl {ppl3} not less than bigram ppl {ppl2}");

    var tinyProbs = CountsToProbs(BuildNgramCounts("ab", 2));
    if (Perplexity("ab", tinyProbs, 2) != 1.0)
        throw new Exception("the sole observed transition must have perplexity 1");
    foreach (string text in new[] { "aa", "ba", "aba", "", "a" })
        if (!double.IsPositiveInfinity(Perplexity(text, tinyProbs, 2)))
            throw new Exception($"expected infinite perplexity for '{text}'");
    if (Sample(tinyProbs, 2, 5, 42) != "ab" ||
        Sample(CountsToProbs(BuildNgramCounts("", 2)), 2, 5, 42) != "")
        throw new Exception("sampling must stop when no context row is available");

    // Test: sample deterministic
    string a = Sample(probs2, 2, 30, 99);
    string b = Sample(probs2, 2, 30, 99);
    if (a != b)
        throw new Exception("sample not deterministic");

    Console.WriteLine("All tests passed.");
}

if (args.Length > 0 && args[0] == "test")
{
    RunTests();
    return;
}

Console.WriteLine("=== Character-level n-gram language model ===");
Console.WriteLine($"Corpus: {Corpus.Length} characters, {new HashSet<char>(Corpus).Count} unique");
Console.WriteLine();

foreach (var (n, name) in new[] { (2, "bigram"), (3, "trigram") })
{
    var counts = BuildNgramCounts(Corpus, n);
    var probs = CountsToProbs(counts);
    double ppl = Perplexity(Corpus, probs, n);
    string generated = Sample(probs, n, 60, 42);
    Console.WriteLine($"{name} (n={n}):");
    Console.WriteLine($"  contexts: {probs.Count}");
    Console.WriteLine($"  perplexity on training data: {ppl:F2}");
    Console.WriteLine($"  sample: '{generated}'");
    Console.WriteLine();
}
