// Cross-entropy, perplexity, and scaling-law utilities.
// Book 1, Chapter 9. C# port — dependency-free single-file app.
//
//   dotnet run Perplexity.cs
//   dotnet run Perplexity.cs -- test

#:property PublishAot=false

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Text.RegularExpressions;

// region: cross-entropy
static double CrossEntropyNats(double[] logProbs)
{
    if (logProbs.Length == 0) throw new ArgumentException("logProbs must not be empty");
    return -logProbs.Sum() / logProbs.Length;
}
// endregion: cross-entropy

// region: perplexity
static double Perplexity(double[] logProbs)
{
    return Math.Exp(CrossEntropyNats(logProbs));
}
// endregion: perplexity

// region: nats-bits
static double NatsToBits(double nats) => nats / Math.Log(2);
static double BitsToNats(double bits) => bits * Math.Log(2);
// endregion: nats-bits

// region: bits-per-byte
static double BitsPerByte(double crossEntropyNatsVal, double avgBytesPerToken)
{
    if (avgBytesPerToken <= 0) throw new ArgumentException("avgBytesPerToken must be positive");
    return NatsToBits(crossEntropyNatsVal) / avgBytesPerToken;
}
// endregion: bits-per-byte

// region: scaling-law
static (double a, double b, double c) FitPowerLaw(double[] compute, double[] loss)
{
    if (compute.Length < 3 || compute.Length != loss.Length)
        throw new ArgumentException("need at least 3 matched (compute, loss) points");

    double cEst = loss.Min() * 0.95;

    double[] logC = compute.Select(c => Math.Log(c)).ToArray();
    double[] logL = loss.Select(l => Math.Log(l - cEst)).ToArray();

    int n = logC.Length;
    double sumX = logC.Sum();
    double sumY = logL.Sum();
    double sumXX = logC.Sum(x => x * x);
    double sumXY = logC.Select((x, i) => x * logL[i]).Sum();

    double denom = n * sumXX - sumX * sumX;
    if (Math.Abs(denom) < 1e-15)
        throw new InvalidOperationException("degenerate data");

    double negB = (n * sumXY - sumX * sumY) / denom;
    double logA = (sumY - negB * sumX) / n;

    return (Math.Exp(logA), -negB, cEst);
}

static double PredictLoss(double compute, double a, double b, double c)
{
    return a * Math.Pow(compute, -b) + c;
}
// endregion: scaling-law

// region: demo
static void RunDemo()
{
    Console.WriteLine("=== Cross-entropy and perplexity ===");
    double lossNats = 2.3;
    double ppl = Math.Exp(lossNats);
    Console.WriteLine($"Loss: {lossNats} nats");
    Console.WriteLine($"Loss in bits: {NatsToBits(lossNats):F4}");
    Console.WriteLine($"Perplexity: {ppl:F2}");
    Console.WriteLine($"Interpretation: the model is as uncertain as choosing");
    Console.WriteLine($"  uniformly among ~{Math.Round(ppl)} tokens at each position.");

    Console.WriteLine("");
    Console.WriteLine("=== Tokeniser comparison (BPB) ===");
    double bpbA = BitsPerByte(2.3, 4.2);
    double bpbB = BitsPerByte(0.7, 1.0);
    Console.WriteLine($"Model A (BPE, 4.2 bytes/tok): PPL={Math.Exp(2.3):F1}, BPB={bpbA:F4}");
    Console.WriteLine($"Model B (char, 1.0 bytes/tok): PPL={Math.Exp(0.7):F1}, BPB={bpbB:F4}");
    Console.WriteLine($"Raw perplexity says A is far worse ({Math.Round(Math.Exp(2.3))} vs {Math.Round(Math.Exp(0.7))})");
    Console.WriteLine($"BPB says A is actually better ({bpbA:F3} vs {bpbB:F3})");

    Console.WriteLine("");
    Console.WriteLine("=== Scaling law fit ===");
    double[] computePts = { 1e17, 1e18, 1e19, 1e20, 1e21 };
    double[] lossPts = { 3.4, 2.9, 2.5, 2.2, 2.0 };
    var (a, b, c) = FitPowerLaw(computePts, lossPts);
    Console.WriteLine($"Fitted: L = {a:F4} * C^(-{b:F4}) + {c:F4}");
    for (int i = 0; i < computePts.Length; i++)
    {
        double pred = PredictLoss(computePts[i], a, b, c);
        // Format like Python: "1e+17" not "1E+017"
        string cFmt = computePts[i].ToString("E0").ToLower();
        // Remove leading zeros in exponent: e+017 -> e+17
        cFmt = System.Text.RegularExpressions.Regex.Replace(cFmt, @"e([+-])0+(\d)", "e$1$2");
        Console.WriteLine($"  C={cFmt}: actual={lossPts[i]:F2}, predicted={pred:F2}");
    }
}

static void RunTests()
{
    // Cross-entropy
    double ce = CrossEntropyNats(new[] { Math.Log(0.5) });
    Debug.Assert(Math.Abs(ce - 0.6931471805599453) < 1e-10);

    // Perplexity uniform
    double[] uniform = Enumerable.Repeat(Math.Log(1.0 / 100), 50).ToArray();
    Debug.Assert(Math.Abs(Perplexity(uniform) - 100.0) < 1e-8);

    // Nats/bits roundtrip
    Debug.Assert(Math.Abs(BitsToNats(NatsToBits(2.3)) - 2.3) < 1e-10);

    // BPB tokeniser comparison
    double bpbA = BitsPerByte(2.3, 4.2);
    double bpbB = BitsPerByte(0.7, 1.0);
    Debug.Assert(Math.Exp(0.7) < Math.Exp(2.3)); // PPL says B wins
    Debug.Assert(bpbA < bpbB); // BPB says A wins

    // Scaling law
    double[] compute = { 1e17, 1e18, 1e19, 1e20, 1e21 };
    double[] loss = { 3.4, 2.9, 2.5, 2.2, 2.0 };
    var (a, b, cc) = FitPowerLaw(compute, loss);
    for (int i = 0; i < compute.Length; i++)
    {
        double pred = PredictLoss(compute[i], a, b, cc);
        Debug.Assert(Math.Abs(pred - loss[i]) / loss[i] < 0.10);
    }

    Console.WriteLine("All tests passed.");
}

if (args.Length > 0 && args[0] == "test")
    RunTests();
else
    RunDemo();
// endregion: demo
