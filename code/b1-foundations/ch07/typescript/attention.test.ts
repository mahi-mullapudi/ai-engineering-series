import {describe, it} from "node:test";
import assert from "node:assert/strict";
import {scaledDotProductAttention, multiHeadAttention, softmax, renderAttention} from "./attention.ts";

describe("attention", () => {
    it("softmax sums to 1", () => {
        const r = softmax([1, 2, 3, 4]);
        assert.ok(Math.abs(r.reduce((a, b) => a + b, 0) - 1.0) < 1e-12);
    });

    it("attention rows sum to 1", () => {
        const Q = [[1, 0], [0, 1], [1, 1]];
        const K = [[1, 0], [0, 1], [0.5, 0.5]];
        const V = [[1, 2], [3, 4], [5, 6]];
        const {weights} = scaledDotProductAttention(Q, K, V);
        for (const row of weights) {
            assert.ok(Math.abs(row.reduce((a, b) => a + b, 0) - 1.0) < 1e-9);
        }
    });

    it("causal mask zeros upper triangle", () => {
        const seq = 4, dK = 3;
        const Q = Array.from({length: seq}, (_, i) =>
            Array.from({length: dK}, (_, j) => (i * dK + j) * 0.1));
        const K = Array.from({length: seq}, (_, i) =>
            Array.from({length: dK}, (_, j) => (i * dK + j) * 0.1 + 0.5));
        const V = Array.from({length: seq}, () => Array(dK).fill(1));
        const {weights} = scaledDotProductAttention(Q, K, V, true);
        for (let i = 0; i < seq; i++) {
            for (let j = i + 1; j < seq; j++) {
                assert.strictEqual(weights[i][j], 0.0);
            }
        }
    });

    it("multi-head causal mask per head", () => {
        const seq = 4, dModel = 4, nHeads = 2;
        const X = Array.from({length: seq}, (_, i) =>
            Array.from({length: dModel}, (_, j) => (i + j + 1) * 0.1));
        const {allWeights} = multiHeadAttention(X, X, X, nHeads, true);
        for (const w of allWeights) {
            for (let i = 0; i < seq; i++) {
                for (let j = i + 1; j < seq; j++) {
                    assert.strictEqual(w[i][j], 0.0);
                }
            }
        }
    });

    it("render produces correct line count", () => {
        const weights = [[0.9, 0.1], [0.3, 0.7]];
        const text = renderAttention(weights, ["a", "b"], ["x", "y"]);
        const lines = text.trim().split("\n");
        assert.strictEqual(lines.length, 3);
    });
});
