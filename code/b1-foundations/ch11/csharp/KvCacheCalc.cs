// KV-cache size calculator and arithmetic intensity reporter.
// Book 1, Chapter 11 — C# port.
//
//     dotnet run KvCacheCalc.cs
//     dotnet run KvCacheCalc.cs -- test

// region: config
var config = new ModelConfig("Llama-3-70B", 8192, 64, 8, 80, 2);
// endregion: config

if (args.Length > 0 && args[0] == "test")
{
    RunTests();
    return;
}

Main();

// region: main
void Main()
{
    Console.WriteLine("=== KV-Cache Size Comparison ===");
    Console.WriteLine();
    Console.WriteLine("Model: Llama-3-70B-style (d=8192, 64 heads, 80 layers, FP16)");
    Console.WriteLine("Sequence length: 4096, Batch size: 32");
    Console.WriteLine();

    var results = CompareAttentionSchemes(8192, 64, 80, 4096, 32, 2);
    foreach (var (scheme, size) in results)
        Console.WriteLine($"  {scheme,-4}: {FormatBytes(size)}");

    long mha = results["MHA"], gqa = results["GQA"], mqa = results["MQA"];
    Console.WriteLine();
    Console.WriteLine($"  GQA saves {Math.Round((1.0 - (double)gqa / mha) * 100)}% vs MHA");
    Console.WriteLine($"  MQA saves {Math.Round((1.0 - (double)mqa / mha) * 100)}% vs MHA");

    Console.WriteLine();
    Console.WriteLine("=== Arithmetic Intensity of Attention ===");
    Console.WriteLine();
    Console.WriteLine($"  {"Seq len",-10} {"d_head",-8} {"FLOPs/byte",-12} Bound");
    double ridge = 156.0;
    foreach (int sl in new[] { 128, 512, 2048, 8192 })
    {
        double ai = AttentionArithmeticIntensity(sl, 128, 2);
        string bound = ai > ridge ? "compute" : "memory";
        Console.WriteLine($"  {sl,-10} {128,-8} {ai,-12:F1} {bound}");
    }
}
// endregion: main

// region: kv-cache-size
long KvCacheBytes(ModelConfig c, int seqLen, int batchSize = 1)
{
    long perLayer = 2L * c.NKvHeads * seqLen * c.DHead * c.DtypeBytes;
    return perLayer * c.NLayers * batchSize;
}
// endregion: kv-cache-size

// region: compare
Dictionary<string, long> CompareAttentionSchemes(
    int dModel, int nHeads, int nLayers, int seqLen, int batchSize = 1, int dtypeBytes = 2)
{
    int gqaGroups = Math.Max(nHeads / 8, 1);
    var configs = new Dictionary<string, ModelConfig>
    {
        ["MHA"] = new("mha", dModel, nHeads, nHeads, nLayers, dtypeBytes),
        ["GQA"] = new("gqa", dModel, nHeads, gqaGroups, nLayers, dtypeBytes),
        ["MQA"] = new("mqa", dModel, nHeads, 1, nLayers, dtypeBytes),
    };
    var results = new Dictionary<string, long>();
    foreach (var (name, c) in configs)
        results[name] = KvCacheBytes(c, seqLen, batchSize);
    return results;
}
// endregion: compare

// region: arithmetic-intensity
double AttentionArithmeticIntensity(int seqLen, int dHead, int dtypeBytes = 2)
{
    double flops = 4.0 * seqLen * seqLen * dHead;
    double bytesMoved = 4.0 * seqLen * dHead * dtypeBytes + 2.0 * seqLen * seqLen * dtypeBytes;
    return bytesMoved > 0 ? flops / bytesMoved : 0.0;
}
// endregion: arithmetic-intensity

string FormatBytes(long n)
{
    if (n >= 1L << 30) return $"{(double)n / (1L << 30):F2} GiB";
    if (n >= 1L << 20) return $"{(double)n / (1L << 20):F2} MiB";
    return $"{(double)n / (1L << 10):F2} KiB";
}

void RunTests()
{
    // GQA with group size 1 equals MQA
    var mqa = new ModelConfig("mqa", 4096, 32, 1, 32, 2);
    var gqa1 = new ModelConfig("gqa1", 4096, 32, 1, 32, 2);
    Assert(KvCacheBytes(mqa, 2048, 4) == KvCacheBytes(gqa1, 2048, 4), "GQA(1) == MQA");

    // GQA with full groups equals MHA
    var mha = new ModelConfig("mha", 4096, 32, 32, 32, 2);
    var gqaFull = new ModelConfig("gqaFull", 4096, 32, 32, 32, 2);
    Assert(KvCacheBytes(mha, 2048, 4) == KvCacheBytes(gqaFull, 2048, 4), "GQA(full) == MHA");

    // GQA between MQA and MHA
    long mqaSize = KvCacheBytes(new("", 4096, 32, 1, 32, 2), 1024);
    long gqaSize = KvCacheBytes(new("", 4096, 32, 8, 32, 2), 1024);
    long mhaSize = KvCacheBytes(new("", 4096, 32, 32, 32, 2), 1024);
    Assert(mqaSize < gqaSize && gqaSize < mhaSize, "MQA < GQA < MHA");

    // Arithmetic intensity increases with seq_len
    double aiShort = AttentionArithmeticIntensity(128, 128);
    double aiLong = AttentionArithmeticIntensity(8192, 128);
    Assert(aiLong > aiShort, "AI increases with seq_len");

    Console.WriteLine("All tests passed.");
}

void Assert(bool cond, string msg)
{
    if (!cond) throw new Exception($"FAIL: {msg}");
    Console.WriteLine($"  PASS: {msg}");
}

record ModelConfig(string Name, int DModel, int NHeads, int NKvHeads, int NLayers, int DtypeBytes)
{
    public int DHead => DModel / NHeads;
}
