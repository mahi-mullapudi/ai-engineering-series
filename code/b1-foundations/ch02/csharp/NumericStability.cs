#:property PublishAot=false
// Numerically stable softmax, log-softmax, cross-entropy, and shape-checking matmul.
// No dependencies. Exact parity with the Python version.
using System;
using System.Collections.Generic;
using System.Linq;

// region: softmax
static double[] Softmax(double[] logits)
{
    double maxVal = logits.Max();
    double[] exps = logits.Select(x => Math.Exp(x - maxVal)).ToArray();
    double total = exps.Sum();
    return exps.Select(e => e / total).ToArray();
}

static double[] LogSoftmax(double[] logits)
{
    double maxVal = logits.Max();
    double logSumExp = Math.Log(logits.Sum(x => Math.Exp(x - maxVal)));
    return logits.Select(x => x - maxVal - logSumExp).ToArray();
}
// endregion: softmax

// region: cross_entropy
static double CrossEntropyFromLogits(double[] logits, int targetIndex)
{
    double[] logProbs = LogSoftmax(logits);
    return -logProbs[targetIndex];
}

static double KlDivergence(double[] p, double[] q)
{
    double result = 0;
    for (int i = 0; i < p.Length; i++)
        if (p[i] > 0) result += p[i] * Math.Log2(p[i] / q[i]);
    return result;
}
// endregion: cross_entropy

// region: matmul
static double[][] CheckedMatmul(double[][] a, double[][] b)
{
    int m = a.Length;
    if (m == 0) throw new InvalidOperationException("matrix A has 0 rows");
    int kA = a[0].Length;
    if (b.Length == 0) throw new InvalidOperationException("matrix B has 0 rows");
    int kB = b.Length;
    int n = b[0].Length;

    if (kA != kB)
        throw new InvalidOperationException(
            $"cannot multiply ({m}x{kA}) @ ({kB}x{n}): A has {kA} columns but B has {kB} rows");

    var result = Enumerable.Range(0, m).Select(_ => new double[n]).ToArray();
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++)
            for (int p = 0; p < kA; p++)
                result[i][j] += a[i][p] * b[p][j];
    return result;
}
// endregion: matmul

static void RunTests()
{
    // Test: softmax sums to one
    var probs = Softmax(new[] { 1.0, 2.0, 3.0 });
    if (Math.Abs(probs.Sum() - 1.0) > 1e-9)
        throw new Exception($"softmax sum: {probs.Sum()}");

    // Test: overflow case
    var overflowProbs = Softmax(new[] { 1000.0, 1001.0, 1002.0 });
    if (overflowProbs.Any(p => double.IsInfinity(p) || double.IsNaN(p)))
        throw new Exception("overflow in softmax");
    if (Math.Abs(overflowProbs.Sum() - 1.0) > 1e-9)
        throw new Exception($"overflow softmax sum: {overflowProbs.Sum()}");

    // Test: naive exp overflows
    if (!double.IsInfinity(Math.Exp(1000.0)))
        throw new Exception("expected overflow");

    // Test: cross-entropy positive
    double loss = CrossEntropyFromLogits(new[] { 2.0, 1.0, 0.1 }, 0);
    if (loss <= 0) throw new Exception($"loss not positive: {loss}");

    // Test: KL divergence zero for identical
    var p = new[] { 0.25, 0.25, 0.25, 0.25 };
    if (Math.Abs(KlDivergence(p, p)) > 1e-12)
        throw new Exception("KL not zero for identical");

    // Test: matmul correct
    var a = new[] { new[] { 1.0, 2.0 }, new[] { 3.0, 4.0 } };
    var b = new[] { new[] { 5.0, 6.0 }, new[] { 7.0, 8.0 } };
    var c = CheckedMatmul(a, b);
    if (c[0][0] != 19 || c[0][1] != 22 || c[1][0] != 43 || c[1][1] != 50)
        throw new Exception("matmul wrong");

    // Test: shape mismatch
    try
    {
        CheckedMatmul(new[] { new[] { 1.0, 2.0 } }, new[] { new[] { 3.0 }, new[] { 4.0 }, new[] { 5.0 } });
        throw new Exception("expected shape error");
    }
    catch (InvalidOperationException e) when (e.Message.Contains("1x2") && e.Message.Contains("3x1"))
    {
        // expected
    }

    Console.WriteLine("All tests passed.");
}

if (args.Length > 0 && args[0] == "test")
{
    RunTests();
    return;
}

Console.WriteLine("=== Numerical stability demonstrations ===");
Console.WriteLine();

var largeLogits = new[] { 1000.0, 1001.0, 1002.0 };
var softProbs = Softmax(largeLogits);
Console.WriteLine($"softmax([1000, 1001, 1002]) = [{string.Join(", ", softProbs.Select(p => p.ToString("F4")))}]");
Console.WriteLine($"  sum = {softProbs.Sum():F6}");
Console.WriteLine();

var logits = new[] { 2.0, 1.0, 0.1 };
var ceLoss = CrossEntropyFromLogits(logits, 0);
Console.WriteLine($"cross_entropy([2.0, 1.0, 0.1], target=0) = {ceLoss:F4}");
Console.WriteLine();

var matA = new[] { new[] { 1.0, 2.0, 3.0 }, new[] { 4.0, 5.0, 6.0 } };
var matB = new[] { new[] { 7.0, 8.0 }, new[] { 9.0, 10.0 }, new[] { 11.0, 12.0 } };
var matC = CheckedMatmul(matA, matB);
Console.WriteLine($"(2x3) @ (3x2) = [[{matC[0][0]}, {matC[0][1]}], [{matC[1][0]}, {matC[1][1]}]]");
Console.WriteLine();

try
{
    CheckedMatmul(new[] { new[] { 1.0, 2.0 } }, new[] { new[] { 3.0, 4.0 }, new[] { 5.0, 6.0 }, new[] { 7.0, 8.0 } });
}
catch (InvalidOperationException e)
{
    Console.WriteLine($"Shape error: {e.Message}");
}
