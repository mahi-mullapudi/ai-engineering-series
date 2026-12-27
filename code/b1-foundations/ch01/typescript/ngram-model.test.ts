import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { CORPUS, buildNgramCounts, countsToProbs, perplexity, sample } from "./ngram-model.ts";

describe("ngram-model", () => {
  it("bigram counts sum to corpus length minus one", () => {
    const counts = buildNgramCounts(CORPUS, 2);
    let total = 0;
    for (const counter of counts.values())
      for (const c of counter.values()) total += c;
    assert.equal(total, CORPUS.length - 1);
  });

  it("trigram counts sum to corpus length minus two", () => {
    const counts = buildNgramCounts(CORPUS, 3);
    let total = 0;
    for (const counter of counts.values())
      for (const c of counter.values()) total += c;
    assert.equal(total, CORPUS.length - 2);
  });

  it("probabilities sum to one for each context", () => {
    const counts = buildNgramCounts(CORPUS, 2);
    const probs = countsToProbs(counts);
    for (const [ctx, dist] of probs) {
      const sum = [...dist.values()].reduce((a, b) => a + b, 0);
      assert.ok(Math.abs(sum - 1.0) < 1e-9, `context '${ctx}' sums to ${sum}`);
    }
  });

  it("perplexity is finite and above one", () => {
    for (const n of [2, 3]) {
      const probs = countsToProbs(buildNgramCounts(CORPUS, n));
      const ppl = perplexity(CORPUS, probs, n);
      assert.ok(ppl > 1.0 && ppl < 1000, `n=${n} ppl=${ppl}`);
    }
  });

  it("trigram perplexity is lower than bigram", () => {
    const biProbs = countsToProbs(buildNgramCounts(CORPUS, 2));
    const triProbs = countsToProbs(buildNgramCounts(CORPUS, 3));
    assert.ok(perplexity(CORPUS, triProbs, 3) < perplexity(CORPUS, biProbs, 2));
  });

  it("perplexity is infinite for unseen or unscorable text", () => {
    const probs = countsToProbs(buildNgramCounts("ab", 2));
    assert.equal(perplexity("ab", probs, 2), 1.0);
    for (const text of ["aa", "ba", "aba", "", "a"]) {
      assert.equal(perplexity(text, probs, 2), Infinity, `text '${text}'`);
    }
  });

  it("sample stops without a context row", () => {
    const probs = countsToProbs(buildNgramCounts("ab", 2));
    assert.equal(sample(probs, 2, 5, 42), "ab");
    assert.equal(sample(new Map(), 2, 5, 42), "");
  });

  it("sample is deterministic with same seed", () => {
    const probs = countsToProbs(buildNgramCounts(CORPUS, 2));
    const a = sample(probs, 2, 30, 99);
    const b = sample(probs, 2, 30, 99);
    assert.equal(a, b);
  });
});
