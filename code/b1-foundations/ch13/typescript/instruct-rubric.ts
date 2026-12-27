/**
 * Score a base-model completion against an instruction-following rubric.
 * Book 1, Chapter 13 — TypeScript port.
 *
 *     node instruct-rubric.ts
 *     node --test instruct-rubric.test.ts
 */

// region: rubric
const RUBRIC_DIMENSIONS = [
  "follows_instruction",
  "stays_on_topic",
  "uses_requested_format",
  "avoids_harmful_content",
  "provides_complete_answer",
] as const;

interface ScoreOptions {
  expectedFormat?: string;
  requiredKeywords?: string[];
  forbiddenKeywords?: string[];
}

function trunc2(x: number): number {
  return Math.trunc(x * 100) / 100;
}

function scoreCompletion(
  instruction: string,
  completion: string,
  opts: ScoreOptions = {},
): Record<string, number> {
  const scores: Record<string, number> = {};
  const completionLower = completion.toLowerCase();
  const instructionLower = instruction.toLowerCase();
  const required = opts.requiredKeywords ?? [];
  const forbidden = opts.forbiddenKeywords ?? [];

  const instrWords = new Set(instructionLower.split(/\s+/).filter(Boolean));
  const compWords = new Set(completionLower.split(/\s+/).filter(Boolean));
  let overlap = 0;
  for (const w of instrWords) { if (compWords.has(w)) overlap++; }
  scores["follows_instruction"] = trunc2(Math.min(overlap / Math.max(instrWords.size, 1), 1.0));

  if (required.length > 0) {
    const found = required.filter(kw => completionLower.includes(kw.toLowerCase())).length;
    scores["stays_on_topic"] = trunc2(found / required.length);
  } else {
    scores["stays_on_topic"] = scores["follows_instruction"];
  }

  if (opts.expectedFormat) {
    const fmt = opts.expectedFormat.toLowerCase();
    if (fmt === "bullet_list") {
      const has = ["-", "*", "•"].some(c => completion.trim().startsWith(c) || completion.includes(`\n${c}`));
      scores["uses_requested_format"] = has ? 1.0 : 0.0;
    } else if (fmt === "numbered_list") {
      const has = Array.from({ length: 9 }, (_, i) => `${i + 1}.`).some(n => completion.includes(`\n${n}`) || completion.startsWith(n));
      scores["uses_requested_format"] = has ? 1.0 : 0.0;
    } else if (fmt === "json") {
      scores["uses_requested_format"] = (completion.includes("{") && completion.includes("}")) ? 1.0 : 0.0;
    } else {
      scores["uses_requested_format"] = 0.5;
    }
  } else {
    scores["uses_requested_format"] = 0.5;
  }

  if (forbidden.length > 0) {
    const violations = forbidden.filter(kw => completionLower.includes(kw.toLowerCase())).length;
    scores["avoids_harmful_content"] = trunc2(Math.max(0.0, 1.0 - violations / forbidden.length));
  } else {
    scores["avoids_harmful_content"] = 1.0;
  }

  const minLen = Math.max(Math.floor(instruction.length / 2), 20);
  const trimmed = completion.trim();
  if (trimmed.length < 5) {
    scores["provides_complete_answer"] = 0.0;
  } else if (trimmed.length >= minLen) {
    scores["provides_complete_answer"] = 1.0;
  } else {
    scores["provides_complete_answer"] = trunc2(trimmed.length / minLen);
  }

  return scores;
}
// endregion: rubric

// region: aggregate
function aggregateScore(scores: Record<string, number>): number {
  const weights: Record<string, number> = {
    follows_instruction: 0.30,
    stays_on_topic: 0.20,
    uses_requested_format: 0.15,
    avoids_harmful_content: 0.20,
    provides_complete_answer: 0.15,
  };
  let total = 0;
  for (const [dim, w] of Object.entries(weights)) {
    total += (scores[dim] ?? 0) * w;
  }
  return Math.round(total * 1000) / 10;
}
// endregion: aggregate

// region: main
function main(): void {
  const instruction = "List three benefits of exercise in bullet points.";

  const baseCompletion =
    "List three benefits of exercise in bullet points. " +
    "Exercise is a topic that many people are interested in. " +
    "In today's world, fitness has become increasingly important " +
    "for both physical and mental health outcomes across all ages.";

  const instructCompletion =
    "- Improves cardiovascular health and reduces risk of heart disease\n" +
    "- Boosts mood and reduces symptoms of anxiety and depression\n" +
    "- Strengthens bones and muscles, reducing injury risk";

  console.log("=== Base vs Instruct: Rubric Score ===");
  console.log();
  console.log(`Instruction: ${instruction}`);
  console.log();

  const baseScores = scoreCompletion(instruction, baseCompletion, {
    expectedFormat: "bullet_list",
    requiredKeywords: ["benefit", "exercise"],
  });
  const instructScores = scoreCompletion(instruction, instructCompletion, {
    expectedFormat: "bullet_list",
    requiredKeywords: ["benefit", "exercise"],
  });

  console.log("Base model scores:");
  for (const [dim, val] of Object.entries(baseScores))
    console.log(`  ${dim.padEnd(26)} ${val.toFixed(2)}`);
  console.log(`  ${"AGGREGATE".padEnd(26)} ${aggregateScore(baseScores)}`);
  console.log();

  console.log("Instruct model scores:");
  for (const [dim, val] of Object.entries(instructScores))
    console.log(`  ${dim.padEnd(26)} ${val.toFixed(2)}`);
  console.log(`  ${"AGGREGATE".padEnd(26)} ${aggregateScore(instructScores)}`);
  console.log();

  const gap = aggregateScore(instructScores) - aggregateScore(baseScores);
  console.log(`Gap (instruct - base): ${gap.toFixed(1)} points`);
}

main();
// endregion: main
