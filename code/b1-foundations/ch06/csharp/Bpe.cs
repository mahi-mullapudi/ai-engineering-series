/// Dependency-free BPE trainer and encoder.
///
/// Book 1, Chapter 6. C# port of bpe.py.
///
///     dotnet run Bpe.cs
///     dotnet run Bpe.cs -- test

using System.Text;

// region: train
static Dictionary<(int, int), int> GetPairs(List<int> tokens)
{
    var pairs = new Dictionary<(int, int), int>();
    for (int i = 0; i < tokens.Count - 1; i++)
    {
        var key = (tokens[i], tokens[i + 1]);
        pairs[key] = pairs.GetValueOrDefault(key, 0) + 1;
    }
    return pairs;
}

static List<int> MergePair(List<int> tokens, int a, int b, int newId)
{
    var result = new List<int>();
    int i = 0;
    while (i < tokens.Count)
    {
        if (i < tokens.Count - 1 && tokens[i] == a && tokens[i + 1] == b)
        {
            result.Add(newId);
            i += 2;
        }
        else
        {
            result.Add(tokens[i]);
            i += 1;
        }
    }
    return result;
}

static (List<(int, int)> merges, Dictionary<int, byte[]> vocab) TrainBpe(string corpus, int numMerges)
{
    byte[] raw = Encoding.UTF8.GetBytes(corpus);
    var tokens = new List<int>(raw.Length);
    foreach (byte b in raw) tokens.Add(b);

    var vocab = new Dictionary<int, byte[]>();
    for (int i = 0; i < 256; i++) vocab[i] = [(byte)i];

    var merges = new List<(int, int)>();

    for (int i = 0; i < numMerges; i++)
    {
        var pairs = GetPairs(tokens);
        if (pairs.Count == 0) break;

        (int, int) bestKey = (0, 0);
        int bestCount = -1;
        foreach (var (key, count) in pairs)
        {
            if (count > bestCount || (count == bestCount && (key.Item1 > bestKey.Item1 || (key.Item1 == bestKey.Item1 && key.Item2 > bestKey.Item2))))
            {
                bestKey = key;
                bestCount = count;
            }
        }

        int a = bestKey.Item1, b = bestKey.Item2;
        int newId = 256 + i;
        tokens = MergePair(tokens, a, b, newId);
        merges.Add((a, b));

        byte[] va = vocab[a], vb = vocab[b];
        byte[] merged = new byte[va.Length + vb.Length];
        va.CopyTo(merged, 0);
        vb.CopyTo(merged, va.Length);
        vocab[newId] = merged;
    }

    return (merges, vocab);
}
// endregion: train

// region: encode
static List<int> Encode(string text, List<(int, int)> merges)
{
    byte[] raw = Encoding.UTF8.GetBytes(text);
    var tokens = new List<int>(raw.Length);
    foreach (byte b in raw) tokens.Add(b);

    for (int i = 0; i < merges.Count; i++)
    {
        var (a, b) = merges[i];
        tokens = MergePair(tokens, a, b, 256 + i);
    }
    return tokens;
}
// endregion: encode

// region: decode
static string Decode(List<int> tokenIds, Dictionary<int, byte[]> vocab)
{
    int totalLen = 0;
    foreach (int tid in tokenIds) totalLen += vocab[tid].Length;
    byte[] buf = new byte[totalLen];
    int offset = 0;
    foreach (int tid in tokenIds)
    {
        byte[] bytes = vocab[tid];
        bytes.CopyTo(buf, offset);
        offset += bytes.Length;
    }
    return Encoding.UTF8.GetString(buf);
}
// endregion: decode

// region: demo
static void Main()
{
    string corpus = "the cat sat on the mat the cat ate the fat rat";
    int numMerges = 10;
    var (merges, vocab) = TrainBpe(corpus, numMerges);

    Console.WriteLine($"Corpus: \"{corpus}\"");
    Console.WriteLine($"Merges learned: {numMerges}");
    Console.WriteLine();

    for (int i = 0; i < merges.Count; i++)
    {
        var (a, b) = merges[i];
        string merged = Encoding.UTF8.GetString(vocab[256 + i]);
        Console.WriteLine($"  Merge {i}: ({a}, {b}) -> {256 + i} = \"{merged}\"");
    }
    Console.WriteLine();

    string testStr = "the cat";
    var encoded = Encode(testStr, merges);
    string decoded = Decode(encoded, vocab);
    Console.WriteLine($"Encode \"{testStr}\": [{string.Join(", ", encoded)}]");
    Console.WriteLine($"Decode back: \"{decoded}\"");
    Console.WriteLine($"Round-trip OK: {decoded == testStr}");

    string emojiStr = "hello \U0001F30D world";
    var encodedE = Encode(emojiStr, merges);
    string decodedE = Decode(encodedE, vocab);
    Console.WriteLine($"\nEncode \"{emojiStr}\": [{string.Join(", ", encodedE)}]");
    Console.WriteLine($"Decode back: \"{decodedE}\"");
    Console.WriteLine($"Round-trip OK: {decodedE == emojiStr}");
}
// endregion: demo

static void RunTests()
{
    // Deterministic merges
    var (m1, _) = TrainBpe("aaabdaaabac", 5);
    var (m2, _2) = TrainBpe("aaabdaaabac", 5);
    for (int i = 0; i < m1.Count; i++)
        System.Diagnostics.Debug.Assert(m1[i] == m2[i], "Merges differ");

    // Round-trip ASCII
    string corpus = "the quick brown fox jumps over the lazy dog";
    var (merges, vocab) = TrainBpe(corpus, 15);
    var enc = Encode(corpus, merges);
    System.Diagnostics.Debug.Assert(Decode(enc, vocab) == corpus, "ASCII round-trip failed");

    // Round-trip Unicode
    string uni = "caf\u00e9 r\u00e9sum\u00e9";
    var (um, uv) = TrainBpe(uni, 10);
    System.Diagnostics.Debug.Assert(Decode(Encode(uni, um), uv) == uni, "Unicode round-trip failed");

    // Round-trip emoji
    string emoji = "hello \U0001F30D\U0001F389 world";
    var (em, ev) = TrainBpe("hello world test", 5);
    System.Diagnostics.Debug.Assert(Decode(Encode(emoji, em), ev) == emoji, "Emoji round-trip failed");

    Console.WriteLine("All tests passed.");
}

if (args.Length > 0 && args[0] == "test")
    RunTests();
else
    Main();
