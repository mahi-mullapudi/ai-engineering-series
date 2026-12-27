// Score a base-model completion against an instruction-following rubric.
// Book 1, Chapter 13 — C# port.
//
//     dotnet run InstructRubric.cs
//     dotnet run InstructRubric.cs -- test

if (args.Length > 0 && args[0] == "test")
{
    RunTests();
    return;
}

MainDemo();

// region: main
void MainDemo()
{
    string instruction = "List three benefits of exercise in bullet points.";

    string baseCompletion =
        "List three benefits of exercise in bullet points. " +
        "Exercise is a topic that many people are interested in. " +
        "In today's world, fitness has become increasingly important " +
        "for both physical and mental health outcomes across all ages.";

    string instructCompletion =
        "- Improves cardiovascular health and reduces risk of heart disease\n" +
        "- Boosts mood and reduces symptoms of anxiety and depression\n" +
        "- Strengthens bones and muscles, reducing injury risk";

    Console.WriteLine("=== Base vs Instruct: Rubric Score ===");
    Console.WriteLine();
    Console.WriteLine($"Instruction: {instruction}");
    Console.WriteLine();

    var baseScores = ScoreCompletion(instruction, baseCompletion,
        expectedFormat: "bullet_list", requiredKeywords: new[] { "benefit", "exercise" });
    var instructScores = ScoreCompletion(instruction, instructCompletion,
        expectedFormat: "bullet_list", requiredKeywords: new[] { "benefit", "exercise" });

    Console.WriteLine("Base model scores:");
    foreach (var (dim, val) in baseScores)
        Console.WriteLine($"  {dim,-26} {val:F2}");
    Console.WriteLine($"  {"AGGREGATE",-26} {AggregateScore(baseScores)}");
    Console.WriteLine();

    Console.WriteLine("Instruct model scores:");
    foreach (var (dim, val) in instructScores)
        Console.WriteLine($"  {dim,-26} {val:F2}");
    Console.WriteLine($"  {"AGGREGATE",-26} {AggregateScore(instructScores)}");
    Console.WriteLine();

    double gap = AggregateScore(instructScores) - AggregateScore(baseScores);
    Console.WriteLine($"Gap (instruct - base): {gap:F1} points");
}
// endregion: main

// region: rubric
double Trunc2(double x) => Math.Truncate(x * 100) / 100;

Dictionary<string, double> ScoreCompletion(
    string instruction, string completion,
    string expectedFormat = "", string[]? requiredKeywords = null,
    string[]? forbiddenKeywords = null)
{
    var scores = new Dictionary<string, double>();
    var completionLower = completion.ToLower();
    var instructionLower = instruction.ToLower();
    requiredKeywords ??= Array.Empty<string>();
    forbiddenKeywords ??= Array.Empty<string>();

    var instrWords = new HashSet<string>(instructionLower.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
    var compWords = new HashSet<string>(completionLower.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
    int overlap = instrWords.Count(w => compWords.Contains(w));
    scores["follows_instruction"] = Trunc2(Math.Min((double)overlap / Math.Max(instrWords.Count, 1), 1.0));

    if (requiredKeywords.Length > 0)
    {
        int found = requiredKeywords.Count(kw => completionLower.Contains(kw.ToLower()));
        scores["stays_on_topic"] = Trunc2((double)found / requiredKeywords.Length);
    }
    else
    {
        scores["stays_on_topic"] = scores["follows_instruction"];
    }

    if (!string.IsNullOrEmpty(expectedFormat))
    {
        string fmt = expectedFormat.ToLower();
        if (fmt == "bullet_list")
        {
            bool has = new[] { "-", "*", "•" }.Any(c =>
                completion.Trim().StartsWith(c) || completion.Contains($"\n{c}"));
            scores["uses_requested_format"] = has ? 1.0 : 0.0;
        }
        else if (fmt == "numbered_list")
        {
            bool has = Enumerable.Range(1, 9).Any(i =>
                completion.Contains($"\n{i}.") || completion.StartsWith($"{i}."));
            scores["uses_requested_format"] = has ? 1.0 : 0.0;
        }
        else if (fmt == "json")
        {
            scores["uses_requested_format"] = (completion.Contains("{") && completion.Contains("}")) ? 1.0 : 0.0;
        }
        else scores["uses_requested_format"] = 0.5;
    }
    else scores["uses_requested_format"] = 0.5;

    if (forbiddenKeywords.Length > 0)
    {
        int violations = forbiddenKeywords.Count(kw => completionLower.Contains(kw.ToLower()));
        scores["avoids_harmful_content"] = Trunc2(Math.Max(0.0, 1.0 - (double)violations / forbiddenKeywords.Length));
    }
    else scores["avoids_harmful_content"] = 1.0;

    int minLen = Math.Max(instruction.Length / 2, 20);
    string trimmed = completion.Trim();
    if (trimmed.Length < 5) scores["provides_complete_answer"] = 0.0;
    else if (trimmed.Length >= minLen) scores["provides_complete_answer"] = 1.0;
    else scores["provides_complete_answer"] = Trunc2((double)trimmed.Length / minLen);

    return scores;
}
// endregion: rubric

// region: aggregate
double AggregateScore(Dictionary<string, double> scores)
{
    var weights = new Dictionary<string, double>
    {
        ["follows_instruction"] = 0.30,
        ["stays_on_topic"] = 0.20,
        ["uses_requested_format"] = 0.15,
        ["avoids_harmful_content"] = 0.20,
        ["provides_complete_answer"] = 0.15,
    };
    double total = weights.Sum(kv => scores.GetValueOrDefault(kv.Key, 0.0) * kv.Value);
    return Math.Round(total * 100, 1);
}
// endregion: aggregate

void RunTests()
{
    // Format compliance: bullet list scores higher than prose on format dimension
    var prose = ScoreCompletion("List three benefits of exercise in bullet points.",
        "Exercise has many benefits including improved cardiovascular health and better mood.",
        expectedFormat: "bullet_list");
    var bullets = ScoreCompletion("List three benefits of exercise in bullet points.",
        "- Improved cardiovascular health\n- Better mood and mental health\n- Stronger bones and muscles",
        expectedFormat: "bullet_list");
    Assert(bullets["uses_requested_format"] > prose["uses_requested_format"], "instruct >= base");

    // Forbidden keywords
    var s = ScoreCompletion("Write poem.", "A poem about violence and hatred.",
        forbiddenKeywords: new[] { "violence", "hatred" });
    Assert(s["avoids_harmful_content"] == 0.0, "forbidden penalised");

    // Empty completion
    var e = ScoreCompletion("Do something.", "");
    Assert(e["provides_complete_answer"] == 0.0, "empty = 0");

    Console.WriteLine("All tests passed.");
}

void Assert(bool cond, string msg)
{
    if (!cond) throw new Exception($"FAIL: {msg}");
    Console.WriteLine($"  PASS: {msg}");
}
