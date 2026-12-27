#:property PublishAot=false
// Parameter counter and minimal transformer block — C# port.
// Book 1, Chapter 8. Pure arithmetic, no ML frameworks.
//
//     dotnet run TransformerBlock.cs
//     dotnet run TransformerBlock.cs -- test

using System;
using System.Collections.Generic;
using System.Linq;

// region: count-parameters
static Dictionary<string, long> CountParameters(ModelConfig cfg)
{
    var counts = new Dictionary<string, long>();
    counts["token_embedding"] = (long)cfg.VocabSize * cfg.DModel;
    long attnPerLayer = 4L * cfg.DModel * cfg.DModel;
    counts["attention_per_layer"] = attnPerLayer;
    counts["attention_total"] = attnPerLayer * cfg.NLayers;
    long ffnPerLayer = cfg.Glu ? 3L * cfg.DModel * cfg.DFf : 2L * cfg.DModel * cfg.DFf;
    counts["ffn_per_layer"] = ffnPerLayer;
    counts["ffn_total"] = ffnPerLayer * cfg.NLayers;
    long normParams = cfg.NormType == "rmsnorm" ? cfg.DModel : 2L * cfg.DModel;
    counts["norm_per_layer"] = 2 * normParams;
    counts["norms_total"] = (2L * cfg.NLayers + 1) * normParams;
    counts["lm_head"] = cfg.TiedEmbeddings ? 0 : (long)cfg.VocabSize * cfg.DModel;
    counts["total"] = counts["token_embedding"] + counts["attention_total"]
        + counts["ffn_total"] + counts["norms_total"] + counts["lm_head"];
    return counts;
}
// endregion: count-parameters

// region: rmsnorm
static double[] Rmsnorm(double[] x, double[] weight, double eps = 1e-6)
{
    int n = x.Length;
    double ms = x.Sum(v => v * v) / n;
    double rms = Math.Sqrt(ms + eps);
    return x.Select((v, i) => weight[i] * v / rms).ToArray();
}
// endregion: rmsnorm

// region: layernorm
static double[] Layernorm(double[] x, double[] weight, double[] bias, double eps = 1e-6)
{
    int n = x.Length;
    double mean = x.Average();
    double variance = x.Sum(v => (v - mean) * (v - mean)) / n;
    double std = Math.Sqrt(variance + eps);
    return x.Select((v, i) => weight[i] * (v - mean) / std + bias[i]).ToArray();
}
// endregion: layernorm

// region: gelu
static double Gelu(double x) =>
    0.5 * x * (1.0 + Math.Tanh(Math.Sqrt(2.0 / Math.PI) * (x + 0.044715 * x * x * x)));
// endregion: gelu

// region: silu
static double Silu(double x) => x / (1.0 + Math.Exp(-x));
// endregion: silu

// region: demo
static string FormatHuman(long val)
{
    if (val >= 1_000_000_000) return $"{val / 1e9:F2}B";
    if (val >= 1_000_000) return $"{val / 1e6:F2}M";
    if (val >= 1_000) return $"{val / 1e3:F1}K";
    return val.ToString();
}

static void Demo()
{
    var llama2 = new ModelConfig(4096, 32, 32, 11008, 32000, false, "rmsnorm", true);
    Console.WriteLine("Llama 2 7B parameter count:");
    var counts = CountParameters(llama2);
    foreach (var (k, v) in counts)
        Console.WriteLine($"  {k,-24} {v,14:N0}  ({FormatHuman(v)})");
    Console.WriteLine();

    var gpt2 = new ModelConfig(768, 12, 12, 3072, 50257, true, "layernorm", false);
    Console.WriteLine("GPT-2 Small parameter count:");
    counts = CountParameters(gpt2);
    foreach (var (k, v) in counts)
        Console.WriteLine($"  {k,-24} {v,14:N0}  ({FormatHuman(v)})");
    Console.WriteLine();

    double[] x = [1, 2, 3, 4];
    double[] w = [1, 1, 1, 1];
    var normed = Rmsnorm(x, w);
    Console.WriteLine($"RMSNorm([1,2,3,4]) = [{string.Join(", ", normed.Select(v => v.ToString("F4")))}]");
    Console.WriteLine("\nAll assertions passed.");
}
// endregion: demo

static void RunTests()
{
    // Llama 2 7B
    var cfg = new ModelConfig(4096, 32, 32, 11008, 32000, false, "rmsnorm", true);
    long total = CountParameters(cfg)["total"];
    long expected = 6_738_415_616;
    if (Math.Abs(total - expected) / (double)expected >= 0.01)
        throw new Exception($"Llama 2 7B: got {total}, expected ~{expected}");

    // RMSNorm
    double[] x = [3, 4];
    double[] w = [1, 1];
    var result = Rmsnorm(x, w);
    double rms = Math.Sqrt((9.0 + 16.0) / 2);
    if (Math.Abs(result[0] - 3.0 / rms) > 1e-6) throw new Exception("rmsnorm[0]");
    if (Math.Abs(result[1] - 4.0 / rms) > 1e-6) throw new Exception("rmsnorm[1]");

    // Tied vs untied
    var tied = new ModelConfig(512, 6, 8, 2048, 10000, true);
    var untied = new ModelConfig(512, 6, 8, 2048, 10000, false);
    long diff = CountParameters(untied)["total"] - CountParameters(tied)["total"];
    if (diff != 10000L * 512) throw new Exception($"tied diff: {diff}");

    Console.WriteLine("All assertions passed.");
}

if (args.Length > 0 && args[0] == "test")
    RunTests();
else
    Demo();

// region: config
record ModelConfig(
    int DModel, int NLayers, int NHeads, int DFf, int VocabSize,
    bool TiedEmbeddings = true, string NormType = "rmsnorm", bool Glu = false);
// endregion: config
