// Tests for sampling.ts — Book 1, Chapter 10.
import { describe, it } from "node:test";
import * as assert from "node:assert/strict";

// Inline implementations for single-file testing (no build step)
class Xorshift32 {
  private state: number;
  constructor(seed: number = 42) {
    this.state = (seed & 0xFFFFFFFF) >>> 0;
    if (this.state === 0) this.state = 1;
  }
  nextU32(): number {
    let x = this.state;
    x ^= (x << 13) & 0xFFFFFFFF; x = x >>> 0;
    x ^= (x >>> 17); x = x >>> 0;
    x ^= (x << 5) & 0xFFFFFFFF; x = x >>> 0;
    this.state = x;
    return this.state;
  }
  nextFloat(): number { return this.nextU32() / 4294967296.0; }
}

function softmax(logits: number[]): number[] {
  const maxL = Math.max(...logits);
  const exps = logits.map((l) => Math.exp(l - maxL));
  const total = exps.reduce((s, v) => s + v, 0);
  return exps.map((e) => e / total);
}

function greedyDecode(logits: number[]): number {
  let maxIdx = 0;
  for (let i = 1; i < logits.length; i++) if (logits[i] > logits[maxIdx]) maxIdx = i;
  return maxIdx;
}

function applyTemperature(logits: number[], t: number): number[] {
  if (t <= 0) throw new Error("temperature must be > 0");
  return logits.map((l) => l / t);
}

function applyTopK(logits: number[], k: number): number[] {
  if (k <= 0 || k >= logits.length) return [...logits];
  const indexed = logits.map((v, i) => ({ v, i }));
  indexed.sort((a, b) => b.v - a.v);
  const threshold = indexed[k - 1].v;
  return logits.map((l) => (l >= threshold ? l : -Infinity));
}

function applyTopP(logits: number[], p: number): number[] {
  if (p >= 1.0) return [...logits];
  if (p <= 0) throw new Error("p must be in (0, 1]");
  const probs = softmax(logits);
  const indexed = probs.map((v, i) => ({ v, i }));
  indexed.sort((a, b) => b.v - a.v);
  let cumsum = 0;
  const keep = new Set<number>();
  for (const { v, i } of indexed) { cumsum += v; keep.add(i); if (cumsum >= p) break; }
  return logits.map((l, i) => (keep.has(i) ? l : -Infinity));
}

function applyMinP(logits: number[], minPVal: number): number[] {
  if (minPVal <= 0) return [...logits];
  const probs = softmax(logits);
  const maxProb = Math.max(...probs);
  const threshold = minPVal * maxProb;
  return logits.map((l, i) => (probs[i] >= threshold ? l : -Infinity));
}

function sampleFromLogits(logits: number[], rng: Xorshift32): number {
  const probs = softmax(logits);
  const r = rng.nextFloat();
  let cumsum = 0;
  for (let i = 0; i < probs.length; i++) { cumsum += probs[i]; if (r < cumsum) return i; }
  return probs.length - 1;
}

function sampleWithParams(
  logits: number[], rng: Xorshift32,
  temperature = 1.0, topK = 0, topP = 1.0, minPVal = 0.0
): number {
  let w = applyTemperature(logits, temperature);
  if (topK > 0) w = applyTopK(w, topK);
  if (topP < 1.0) w = applyTopP(w, topP);
  if (minPVal > 0.0) w = applyMinP(w, minPVal);
  return sampleFromLogits(w, rng);
}

describe("greedy", () => {
  it("picks max", () => { assert.equal(greedyDecode([1, 3, 2]), 1); });
});

describe("softmax", () => {
  it("sums to 1", () => {
    const s = softmax([2, 1, 0.5, -1]).reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(s - 1) < 1e-10);
  });
});

describe("temperature", () => {
  it("low concentrates", () => {
    const low = softmax(applyTemperature([2, 1, 0.5, -1], 0.1));
    const high = softmax(applyTemperature([2, 1, 0.5, -1], 5.0));
    assert.ok(low[0] > high[0]);
  });
});

describe("top-k", () => {
  it("masks correctly", () => {
    const r = applyTopK([3, 1, 2, 0.5], 2);
    assert.equal(r[0], 3);
    assert.equal(r[2], 2);
    assert.equal(r[1], -Infinity);
    assert.equal(r[3], -Infinity);
  });
});

describe("top-p", () => {
  it("p=1.0 keeps all", () => {
    const logits = [2, 1, 0.5, -1, -2];
    const r = applyTopP(logits, 1.0);
    assert.deepEqual(r, logits);
  });

  it("p=1.0 equals plain temperature sampling", () => {
    const logits = [2, 1, 0.5, -1, -2];
    const rng1 = new Xorshift32(123);
    const t1 = Array.from({ length: 20 }, () => sampleWithParams(logits, rng1, 0.7));
    const rng2 = new Xorshift32(123);
    const t2 = Array.from({ length: 20 }, () => sampleWithParams(logits, rng2, 0.7, 0, 1.0));
    assert.deepEqual(t1, t2);
  });
});

describe("xorshift deterministic", () => {
  it("same seed same sequence", () => {
    const a = new Xorshift32(42), b = new Xorshift32(42);
    for (let i = 0; i < 100; i++) assert.equal(a.nextU32(), b.nextU32());
  });
});

describe("beam search", () => {
  it("finds best path", () => {
    function fixedLm(_seq: number[]): number[] {
      return [Math.log(0.6), Math.log(0.3), Math.log(0.1)];
    }
    const beams = (() => {
      let bs: Array<[number[], number]> = [[[], 0]];
      for (let s = 0; s < 3; s++) {
        const cands: Array<[number[], number]> = [];
        for (const [seq, sc] of bs) {
          const lps = fixedLm(seq);
          for (let t = 0; t < lps.length; t++) cands.push([[...seq, t], sc + lps[t]]);
        }
        cands.sort((a, b) => b[1] - a[1]);
        bs = cands.slice(0, 2);
      }
      return bs;
    })();
    assert.deepEqual(beams[0][0], [0, 0, 0]);
  });
});
