#:property PublishAot=false
// Scaled dot-product attention from scratch — C# port.
// Book 1, Chapter 7, Project P3: Attention Visualizer.
// Pure arithmetic, no ML frameworks.
//
//     dotnet run Attention.cs
//     dotnet run Attention.cs -- test

using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;

// region: softmax
static double[] Softmax(double[] xs)
{
    double mx = xs.Max();
    double[] exps = xs.Select(x => Math.Exp(x - mx)).ToArray();
    double total = exps.Sum();
    return exps.Select(e => e / total).ToArray();
}
// endregion: softmax

// region: dot
static double Dot(double[] a, double[] b)
{
    double s = 0;
    for (int i = 0; i < a.Length; i++) s += a[i] * b[i];
    return s;
}
// endregion: dot

// region: matmul
static double[][] Matmul(double[][] a, double[][] b)
{
    int rows = a.Length, cols = b[0].Length, inner = b.Length;
    var result = new double[rows][];
    for (int i = 0; i < rows; i++)
    {
        result[i] = new double[cols];
        for (int j = 0; j < cols; j++)
        {
            double s = 0;
            for (int k = 0; k < inner; k++) s += a[i][k] * b[k][j];
            result[i][j] = s;
        }
    }
    return result;
}
// endregion: matmul

// region: transpose
static double[][] Transpose(double[][] m)
{
    int rows = m.Length, cols = m[0].Length;
    var t = new double[cols][];
    for (int j = 0; j < cols; j++)
    {
        t[j] = new double[rows];
        for (int i = 0; i < rows; i++) t[j][i] = m[i][j];
    }
    return t;
}
// endregion: transpose

// region: scaled-dot-product-attention
static (double[][] output, double[][] weights) ScaledDotProductAttention(
    double[][] Q, double[][] K, double[][] V, bool causal = false)
{
    int dK = Q[0].Length;
    double scale = Math.Sqrt(dK);
    var KT = Transpose(K);
    var scores = Matmul(Q, KT);
    for (int i = 0; i < scores.Length; i++)
        for (int j = 0; j < scores[i].Length; j++)
            scores[i][j] /= scale;

    if (causal)
    {
        for (int i = 0; i < scores.Length; i++)
            for (int j = i + 1; j < scores[i].Length; j++)
                scores[i][j] = double.NegativeInfinity;
    }

    var weights = scores.Select(row => Softmax(row)).ToArray();
    var output = Matmul(weights, V);
    return (output, weights);
}
// endregion: scaled-dot-product-attention

// region: split-heads
static double[][][] SplitHeads(double[][] X, int nHeads)
{
    int dModel = X[0].Length, dK = dModel / nHeads;
    var heads = new double[nHeads][][];
    for (int h = 0; h < nHeads; h++)
    {
        int start = h * dK;
        heads[h] = X.Select(row => row.Skip(start).Take(dK).ToArray()).ToArray();
    }
    return heads;
}
// endregion: split-heads

// region: merge-heads
static double[][] MergeHeads(double[][][] heads)
{
    int seqLen = heads[0].Length;
    var merged = new double[seqLen][];
    for (int t = 0; t < seqLen; t++)
        merged[t] = heads.SelectMany(h => h[t]).ToArray();
    return merged;
}
// endregion: merge-heads

// region: multi-head-attention
static (double[][] output, double[][][] allWeights) MultiHeadAttention(
    double[][] Q, double[][] K, double[][] V, int nHeads, bool causal = false)
{
    var qHeads = SplitHeads(Q, nHeads);
    var kHeads = SplitHeads(K, nHeads);
    var vHeads = SplitHeads(V, nHeads);
    var outputs = new List<double[][]>();
    var allWeights = new List<double[][]>();
    for (int h = 0; h < nHeads; h++)
    {
        var (o, w) = ScaledDotProductAttention(qHeads[h], kHeads[h], vHeads[h], causal);
        outputs.Add(o);
        allWeights.Add(w);
    }
    return (MergeHeads(outputs.ToArray()), allWeights.ToArray());
}
// endregion: multi-head-attention

// region: render-attention
static string RenderAttention(double[][] weights, string[]? rowLabels = null, string[]? colLabels = null)
{
    int seqQ = weights.Length, seqK = weights[0].Length;
    rowLabels ??= Enumerable.Range(0, seqQ).Select(i => i.ToString()).ToArray();
    colLabels ??= Enumerable.Range(0, seqK).Select(i => i.ToString()).ToArray();
    int maxRowW = rowLabels.Max(r => r.Length);
    int colW = Math.Max(colLabels.Max(c => c.Length), 1);

    static string PickChar(double v) => v < 0.05 ? " " : v < 0.20 ? "." : v < 0.50 ? "o" : v < 0.80 ? "O" : "#";
    string Center(string s, int w) { int pad = w - s.Length; int left = pad / 2; return new string(' ', left) + s + new string(' ', pad - left); }

    var sb = new StringBuilder();
    sb.Append(new string(' ', maxRowW + 1));
    foreach (var c in colLabels) sb.Append(Center(c, colW + 1));
    sb.AppendLine();

    for (int i = 0; i < seqQ; i++)
    {
        sb.Append(rowLabels[i].PadLeft(maxRowW));
        sb.Append(' ');
        foreach (var w in weights[i]) sb.Append(Center(PickChar(w), colW + 1));
        if (i < seqQ - 1) sb.AppendLine();
    }
    return sb.ToString();
}
// endregion: render-attention

// region: demo
static void Demo()
{
    int seqLen = 5, dModel = 4, nHeads = 2;
    var X = new double[seqLen][];
    for (int i = 0; i < seqLen; i++)
    {
        X[i] = new double[dModel];
        for (int j = 0; j < dModel; j++)
            X[i][j] = (i + 1.0) * (j + 1.0) / (dModel * seqLen);
    }
    string[] tokens = ["The", "cat", "sat", "on", "mat"];
    var (_, allWeights) = MultiHeadAttention(X, X, X, nHeads, true);
    for (int h = 0; h < allWeights.Length; h++)
    {
        Console.WriteLine($"Head {h}:");
        Console.WriteLine(RenderAttention(allWeights[h], tokens, tokens));
        Console.WriteLine("");
    }
    foreach (var w in allWeights)
        foreach (var row in w)
            if (Math.Abs(row.Sum() - 1.0) > 1e-9) throw new Exception($"row sum {row.Sum()}");
    foreach (var w in allWeights)
        for (int i = 0; i < w.Length; i++)
            for (int j = i + 1; j < w[i].Length; j++)
                if (w[i][j] != 0.0) throw new Exception($"causal mask broken at ({i},{j})");
    Console.WriteLine("All assertions passed.");
}
// endregion: demo

static void RunTests()
{
    // Test 1: rows sum to 1
    var Q = new double[][] { [1, 0], [0, 1], [1, 1] };
    var K = new double[][] { [1, 0], [0, 1], [0.5, 0.5] };
    var V = new double[][] { [1, 2], [3, 4], [5, 6] };
    var (_, w1) = ScaledDotProductAttention(Q, K, V);
    foreach (var row in w1)
        if (Math.Abs(row.Sum() - 1.0) > 1e-9) throw new Exception("row sum != 1");

    // Test 2: causal mask
    int seq = 4, dK = 3;
    var Qc = Enumerable.Range(0, seq).Select(i =>
        Enumerable.Range(0, dK).Select(j => (i * dK + j) * 0.1).ToArray()).ToArray();
    var Kc = Enumerable.Range(0, seq).Select(i =>
        Enumerable.Range(0, dK).Select(j => (i * dK + j) * 0.1 + 0.5).ToArray()).ToArray();
    var Vc = Enumerable.Range(0, seq).Select(_ => Enumerable.Repeat(1.0, dK).ToArray()).ToArray();
    var (_, w2) = ScaledDotProductAttention(Qc, Kc, Vc, causal: true);
    for (int i = 0; i < seq; i++)
        for (int j = i + 1; j < seq; j++)
            if (w2[i][j] != 0.0) throw new Exception($"causal at ({i},{j})");

    Console.WriteLine("All assertions passed.");
}

if (args.Length > 0 && args[0] == "test")
    RunTests();
else
    Demo();
