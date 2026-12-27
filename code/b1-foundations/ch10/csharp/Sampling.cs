// Sampling strategies: greedy, temperature, top-k, top-p, min-p, beam search.
// Book 1, Chapter 10. C# port — dependency-free single-file app.
// Uses identical xorshift32 PRNG for cross-language parity.
//
//   dotnet run Sampling.cs
//   dotnet run Sampling.cs -- test

#:property PublishAot=false

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;

// region: softmax
static double[] Softmax(double[] logits)
{
    double maxL = logits.Max();
    double[] exps = logits.Select(l => Math.Exp(l - maxL)).ToArray();
    double total = exps.Sum();
    return exps.Select(e => e / total).ToArray();
}
// endregion: softmax

// region: greedy
static int Greedy(double[] logits)
{
    int maxIdx = 0;
    for (int i = 1; i < logits.Length; i++)
        if (logits[i] > logits[maxIdx]) maxIdx = i;
    return maxIdx;
}
// endregion: greedy

// region: temperature
static double[] ApplyTemperature(double[] logits, double temperature)
{
    if (temperature <= 0) throw new ArgumentException("temperature must be > 0");
    return logits.Select(l => l / temperature).ToArray();
}
// endregion: temperature

// region: top-k
static double[] ApplyTopK(double[] logits, int k)
{
    if (k <= 0 || k >= logits.Length) return (double[])logits.Clone();
    var sorted = logits.Select((v, i) => (v, i)).OrderByDescending(x => x.v).ToArray();
    double threshold = sorted[k - 1].v;
    return logits.Select(l => l >= threshold ? l : double.NegativeInfinity).ToArray();
}
// endregion: top-k

// region: top-p
static double[] ApplyTopP(double[] logits, double p)
{
    if (p >= 1.0) return (double[])logits.Clone();
    if (p <= 0.0) throw new ArgumentException("p must be in (0, 1]");
    double[] probs = Softmax(logits);
    var indexed = probs.Select((v, i) => (v, i)).OrderByDescending(x => x.v).ToArray();
    double cumsum = 0;
    var keep = new HashSet<int>();
    foreach (var (v, i) in indexed)
    {
        cumsum += v;
        keep.Add(i);
        if (cumsum >= p) break;
    }
    return logits.Select((l, i) => keep.Contains(i) ? l : double.NegativeInfinity).ToArray();
}
// endregion: top-p

// region: min-p
static double[] ApplyMinP(double[] logits, double minPVal)
{
    if (minPVal <= 0) return (double[])logits.Clone();
    double[] probs = Softmax(logits);
    double maxProb = probs.Max();
    double threshold = minPVal * maxProb;
    return logits.Select((l, i) => probs[i] >= threshold ? l : double.NegativeInfinity).ToArray();
}
// endregion: min-p

// region: sample
static int Sample(double[] logits, Xorshift32 rng)
{
    double[] probs = Softmax(logits);
    double r = rng.NextFloat();
    double cumsum = 0;
    for (int i = 0; i < probs.Length; i++)
    {
        cumsum += probs[i];
        if (r < cumsum) return i;
    }
    return probs.Length - 1;
}
// endregion: sample

// region: compose
static int SampleWithParams(
    double[] logits, Xorshift32 rng,
    double temperature = 1.0, int topK = 0, double topP = 1.0, double minPVal = 0.0)
{
    double[] working = ApplyTemperature(logits, temperature);
    if (topK > 0) working = ApplyTopK(working, topK);
    if (topP < 1.0) working = ApplyTopP(working, topP);
    if (minPVal > 0.0) working = ApplyMinP(working, minPVal);
    return Sample(working, rng);
}
// endregion: compose

// region: beam-search
static List<(List<int> seq, double score)> BeamSearch(
    Func<List<int>, double[]> logProbsFn,
    int beamWidth = 3, int maxSteps = 4, int eosToken = -1)
{
    var beams = new List<(List<int> seq, double score)> { (new List<int>(), 0.0) };

    for (int step = 0; step < maxSteps; step++)
    {
        var candidates = new List<(List<int> seq, double score)>();
        foreach (var (seq, score) in beams)
        {
            if (seq.Count > 0 && seq[^1] == eosToken)
            {
                candidates.Add((seq, score));
                continue;
            }
            double[] nextLps = logProbsFn(seq);
            for (int t = 0; t < nextLps.Length; t++)
            {
                var newSeq = new List<int>(seq) { t };
                candidates.Add((newSeq, score + nextLps[t]));
            }
        }
        candidates.Sort((a, b) => b.score.CompareTo(a.score));
        beams = candidates.Take(beamWidth).ToList();
    }
    return beams;
}
// endregion: beam-search

// region: demo
static void RunDemo()
{
    double[] logits = { 2.0, 1.0, 0.5, -1.0, -2.0 };
    var rng = new Xorshift32(42);

    Console.WriteLine("=== Greedy ===");
    Console.WriteLine($"Token: {Greedy(logits)}");

    Console.WriteLine("");
    Console.WriteLine("=== Temperature effects ===");
    foreach (double temp in new[] { 0.5, 1.0, 2.0 })
    {
        var probs = Softmax(ApplyTemperature(logits, temp));
        var formatted = string.Join(", ", probs.Select(p => $"'{p:F4}'"));
        Console.WriteLine($"  T={temp:F1}: [{formatted}]");
    }

    Console.WriteLine("");
    Console.WriteLine("=== Sampling with params (seed=42) ===");
    rng = new Xorshift32(42);
    var tokens1 = Enumerable.Range(0, 10).Select(_ => SampleWithParams(logits, rng, temperature: 0.8, topP: 0.9)).ToArray();
    Console.WriteLine($"  T=0.8, top_p=0.9: [{string.Join(", ", tokens1)}]");

    rng = new Xorshift32(42);
    var tokens2 = Enumerable.Range(0, 10).Select(_ => SampleWithParams(logits, rng, temperature: 0.8, topK: 3)).ToArray();
    Console.WriteLine($"  T=0.8, top_k=3:   [{string.Join(", ", tokens2)}]");

    Console.WriteLine("");
    Console.WriteLine("=== Beam search (toy) ===");
    int vocabSize = 3;
    double[] ToyLm(List<int> seq)
    {
        double[] b = { -1.0, -1.5, -2.0 };
        if (seq.Count > 0)
        {
            int shift = seq[^1];
            return Enumerable.Range(0, vocabSize).Select(i => b[(i - shift % vocabSize + vocabSize) % vocabSize]).ToArray();
        }
        return b;
    }

    var beams = BeamSearch(ToyLm, beamWidth: 3, maxSteps: 3);
    foreach (var (seq, score) in beams)
        Console.WriteLine($"  [{string.Join(", ", seq)}] score={score:F3}");
}

static void RunTests()
{
    // Greedy
    Debug.Assert(Greedy(new[] { 1.0, 3.0, 2.0 }) == 1);

    // Softmax sums to 1
    var s = Softmax(new[] { 2.0, 1.0, 0.5, -1.0 });
    Debug.Assert(Math.Abs(s.Sum() - 1.0) < 1e-10);

    // Top-p=1.0 equals temperature-only
    double[] logits = { 2.0, 1.0, 0.5, -1.0, -2.0 };
    var rng1 = new Xorshift32(123);
    var t1 = Enumerable.Range(0, 20).Select(_ => SampleWithParams(logits, rng1, temperature: 0.7)).ToArray();
    var rng2 = new Xorshift32(123);
    var t2 = Enumerable.Range(0, 20).Select(_ => SampleWithParams(logits, rng2, temperature: 0.7, topP: 1.0)).ToArray();
    Debug.Assert(t1.SequenceEqual(t2));

    // Xorshift deterministic
    var a = new Xorshift32(42);
    var b = new Xorshift32(42);
    for (int i = 0; i < 100; i++) Debug.Assert(a.NextU32() == b.NextU32());

    Console.WriteLine("All tests passed.");
}

if (args.Length > 0 && args[0] == "test")
    RunTests();
else
    RunDemo();
// endregion: demo

// region: prng
class Xorshift32
{
    private uint _state;

    public Xorshift32(uint seed = 42)
    {
        _state = seed == 0 ? 1u : seed;
    }

    public uint NextU32()
    {
        uint x = _state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        _state = x;
        return _state;
    }

    public double NextFloat() => NextU32() / 4294967296.0;
}
// endregion: prng
