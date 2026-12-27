// Tests for perplexity.ts — Book 1, Chapter 9.
import { describe, it } from "node:test";
import * as assert from "node:assert/strict";

// Inline the functions for testing (single-file, no build step)
function crossEntropyNats(logProbs: number[]): number {
  if (logProbs.length === 0) throw new Error("logProbs must not be empty");
  return -logProbs.reduce((s, v) => s + v, 0) / logProbs.length;
}

function perplexity(logProbs: number[]): number {
  return Math.exp(crossEntropyNats(logProbs));
}

function natsToBits(nats: number): number { return nats / Math.LN2; }
function bitsToNats(bits: number): number { return bits * Math.LN2; }

function bitsPerByte(ceNats: number, avgBytesPerToken: number): number {
  if (avgBytesPerToken <= 0) throw new Error("avgBytesPerToken must be positive");
  return natsToBits(ceNats) / avgBytesPerToken;
}

function fitPowerLaw(compute: number[], loss: number[]): [number, number, number] {
  if (compute.length < 3 || compute.length !== loss.length)
    throw new Error("need at least 3 matched points");
  const cEst = Math.min(...loss) * 0.95;
  const logC = compute.map((c) => Math.log(c));
  const logL = loss.map((l) => Math.log(l - cEst));
  const n = logC.length;
  const sumX = logC.reduce((s, v) => s + v, 0);
  const sumY = logL.reduce((s, v) => s + v, 0);
  const sumXX = logC.reduce((s, v) => s + v * v, 0);
  const sumXY = logC.reduce((s, v, i) => s + v * logL[i], 0);
  const denom = n * sumXX - sumX * sumX;
  const negB = (n * sumXY - sumX * sumY) / denom;
  const logA = (sumY - negB * sumX) / n;
  return [Math.exp(logA), -negB, cEst];
}

function predictLoss(c: number, a: number, b: number, cc: number): number {
  return a * Math.pow(c, -b) + cc;
}

describe("cross-entropy", () => {
  it("single token", () => {
    const lp = [Math.log(0.5)];
    assert.ok(Math.abs(crossEntropyNats(lp) - 0.6931471805599453) < 1e-10);
  });

  it("multiple tokens", () => {
    const lps = [Math.log(0.5), Math.log(0.25), Math.log(0.1)];
    const expected = -(Math.log(0.5) + Math.log(0.25) + Math.log(0.1)) / 3;
    assert.ok(Math.abs(crossEntropyNats(lps) - expected) < 1e-10);
  });
});

describe("perplexity", () => {
  it("uniform 1/100 gives PPL 100", () => {
    const lps = Array(50).fill(Math.log(1 / 100));
    assert.ok(Math.abs(perplexity(lps) - 100.0) < 1e-8);
  });

  it("perfect prediction gives PPL 1", () => {
    assert.ok(Math.abs(perplexity([0, 0, 0]) - 1.0) < 1e-10);
  });
});

describe("nats/bits", () => {
  it("roundtrip", () => {
    for (const v of [0.5, 1.0, 2.3, 7.0]) {
      assert.ok(Math.abs(bitsToNats(natsToBits(v)) - v) < 1e-10);
    }
  });

  it("1 nat = 1.4427 bits", () => {
    assert.ok(Math.abs(natsToBits(1.0) - 1.4426950408889634) < 1e-10);
  });
});

describe("bits-per-byte tokeniser comparison", () => {
  it("BPB reverses the PPL ranking", () => {
    const bpbA = bitsPerByte(2.3, 4.2);
    const bpbB = bitsPerByte(0.7, 1.0);
    // PPL says B wins
    assert.ok(Math.exp(0.7) < Math.exp(2.3));
    // BPB says A wins
    assert.ok(bpbA < bpbB);
  });
});

describe("scaling law", () => {
  const compute = [1e17, 1e18, 1e19, 1e20, 1e21];
  const loss = [3.4, 2.9, 2.5, 2.2, 2.0];

  it("reproduces data within 10%", () => {
    const [a, b, c] = fitPowerLaw(compute, loss);
    for (let i = 0; i < compute.length; i++) {
      const pred = predictLoss(compute[i], a, b, c);
      assert.ok(Math.abs(pred - loss[i]) / loss[i] < 0.10);
    }
  });

  it("monotone decreasing", () => {
    const [a, b, c] = fitPowerLaw(compute, loss);
    const preds = compute.map((ci) => predictLoss(ci, a, b, c));
    for (let i = 0; i < preds.length - 1; i++) {
      assert.ok(preds[i] > preds[i + 1]);
    }
  });
});
