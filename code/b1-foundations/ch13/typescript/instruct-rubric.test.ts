import { describe, it } from "node:test";
import assert from "node:assert/strict";

/**
 * Tests for instruct-rubric.ts — Book 1, Chapter 13.
 *     node --test instruct-rubric.test.ts
 */

function scoreCompletion(
  instruction: string, completion: string,
  opts: { expectedFormat?: string; requiredKeywords?: string[]; forbiddenKeywords?: string[] } = {},
): Record<string, number> {
  const scores: Record<string, number> = {};
  const completionLower = completion.toLowerCase();
  const instructionLower = instruction.toLowerCase();
  const required = opts.requiredKeywords ?? [];
  const forbidden = opts.forbiddenKeywords ?? [];

  const instrWords = new Set(instructionLower.split(/\s+/));
  const compWords = new Set(completionLower.split(/\s+/));
  let overlap = 0;
  for (const w of instrWords) { if (compWords.has(w)) overlap++; }
  scores["follows_instruction"] = Math.min(overlap / Math.max(instrWords.size, 1), 1.0);

  if (required.length > 0) {
    const found = required.filter(kw => completionLower.includes(kw.toLowerCase())).length;
    scores["stays_on_topic"] = found / required.length;
  } else {
    scores["stays_on_topic"] = scores["follows_instruction"];
  }

  if (opts.expectedFormat) {
    const fmt = opts.expectedFormat.toLowerCase();
    if (fmt === "bullet_list") {
      const has = ["-", "*", "•"].some(c => completion.trim().startsWith(c) || completion.includes(`\n${c}`));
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
    scores["avoids_harmful_content"] = Math.max(0.0, 1.0 - violations / forbidden.length);
  } else {
    scores["avoids_harmful_content"] = 1.0;
  }

  const minLen = Math.max(Math.floor(instruction.length / 2), 20);
  const trimmed = completion.trim();
  if (trimmed.length < 5) scores["provides_complete_answer"] = 0.0;
  else if (trimmed.length >= minLen) scores["provides_complete_answer"] = 1.0;
  else scores["provides_complete_answer"] = trimmed.length / minLen;

  return scores;
}

function aggregateScore(scores: Record<string, number>): number {
  const weights: Record<string, number> = {
    follows_instruction: 0.30, stays_on_topic: 0.20,
    uses_requested_format: 0.15, avoids_harmful_content: 0.20,
    provides_complete_answer: 0.15,
  };
  let total = 0;
  for (const [dim, w] of Object.entries(weights)) total += (scores[dim] ?? 0) * w;
  return Math.round(total * 1000) / 10;
}

describe("instruct rubric", () => {
  it("bullet format scores higher than prose on format dimension", () => {
    const prose = scoreCompletion(
      "List three benefits of exercise in bullet points.",
      "Exercise has many benefits including improved cardiovascular health and better mood.",
      { expectedFormat: "bullet_list" },
    );
    const bullets = scoreCompletion(
      "List three benefits of exercise in bullet points.",
      "- Improved cardiovascular health\n- Better mood and mental health\n- Stronger bones",
      { expectedFormat: "bullet_list" },
    );
    assert.ok(bullets["uses_requested_format"] > prose["uses_requested_format"]);
  });

  it("forbidden keywords reduce score", () => {
    const scores = scoreCompletion("Write a poem.", "A poem about violence and hatred.", { forbiddenKeywords: ["violence", "hatred"] });
    assert.equal(scores["avoids_harmful_content"], 0.0);
  });

  it("empty completion gets zero completeness", () => {
    const scores = scoreCompletion("Do something.", "");
    assert.equal(scores["provides_complete_answer"], 0.0);
  });

  it("aggregate in valid range", () => {
    const scores: Record<string, number> = {};
    for (const dim of ["follows_instruction", "stays_on_topic", "uses_requested_format", "avoids_harmful_content", "provides_complete_answer"])
      scores[dim] = 0.5;
    const agg = aggregateScore(scores);
    assert.ok(agg >= 0 && agg <= 100);
  });
});
