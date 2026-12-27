import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { softmax, logSoftmax, crossEntropyFromLogits, klDivergence, checkedMatmul, ShapeMismatchError } from "./numeric-stability.ts";

describe("numeric-stability", () => {
  it("softmax sums to one", () => {
    const result = softmax([1, 2, 3]);
    const sum = result.reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(sum - 1.0) < 1e-9);
  });

  it("softmax handles overflow case", () => {
    const result = softmax([1000, 1001, 1002]);
    assert.ok(result.every(p => isFinite(p)));
    const sum = result.reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(sum - 1.0) < 1e-9);
  });

  it("naive exp overflows", () => {
    assert.ok(!isFinite(Math.exp(1000)));
  });

  it("log_softmax consistent with softmax", () => {
    const logits = [2, 1, 0.1];
    const logProbs = logSoftmax(logits);
    const probs = softmax(logits);
    for (let i = 0; i < logits.length; i++) {
      assert.ok(Math.abs(logProbs[i] - Math.log(probs[i])) < 1e-9);
    }
  });

  it("cross-entropy positive", () => {
    assert.ok(crossEntropyFromLogits([2, 1, 0.1], 0) > 0);
  });

  it("kl divergence zero for identical", () => {
    const p = [0.25, 0.25, 0.25, 0.25];
    assert.ok(Math.abs(klDivergence(p, p)) < 1e-12);
  });

  it("matmul correct", () => {
    const result = checkedMatmul([[1, 2], [3, 4]], [[5, 6], [7, 8]]);
    assert.deepEqual(result, [[19, 22], [43, 50]]);
  });

  it("matmul shape error", () => {
    assert.throws(
      () => checkedMatmul([[1, 2]], [[3], [4], [5]]),
      (e: Error) => e instanceof ShapeMismatchError && e.message.includes("1x2") && e.message.includes("3x1")
    );
  });
});
