import {describe, it} from "node:test";
import assert from "node:assert/strict";
import {countParameters, rmsnorm, layernorm, gelu, silu} from "./transformer-block.ts";
import type {ModelConfig} from "./transformer-block.ts";

describe("transformer block", () => {
    it("Llama 2 7B param count within 1%", () => {
        const cfg: ModelConfig = {
            dModel: 4096, nLayers: 32, nHeads: 32, dFf: 11008,
            vocabSize: 32000, tiedEmbeddings: false, normType: "rmsnorm", glu: true,
        };
        const total = countParameters(cfg)["total"];
        const expected = 6_738_415_616;
        assert.ok(Math.abs(total - expected) / expected < 0.01,
            `got ${total}, expected ~${expected}`);
    });

    it("rmsnorm unit weight divides by RMS", () => {
        const x = [3, 4];
        const w = [1, 1];
        const result = rmsnorm(x, w);
        const rms = Math.sqrt((9 + 16) / 2);
        assert.ok(Math.abs(result[0] - 3 / rms) < 1e-6);
        assert.ok(Math.abs(result[1] - 4 / rms) < 1e-6);
    });

    it("layernorm zero mean", () => {
        const x = [1, 2, 3, 4, 5];
        const w = [1, 1, 1, 1, 1];
        const b = [0, 0, 0, 0, 0];
        const result = layernorm(x, w, b);
        const mean = result.reduce((s, v) => s + v, 0) / result.length;
        assert.ok(Math.abs(mean) < 1e-6);
    });

    it("gelu(0) = 0", () => {
        assert.ok(Math.abs(gelu(0)) < 1e-10);
    });

    it("silu(0) = 0", () => {
        assert.ok(Math.abs(silu(0)) < 1e-10);
    });

    it("tied saves vocab*d_model params", () => {
        const base: ModelConfig = {
            dModel: 512, nLayers: 6, nHeads: 8, dFf: 2048,
            vocabSize: 10000, tiedEmbeddings: true, normType: "rmsnorm", glu: false,
        };
        const untied: ModelConfig = {...base, tiedEmbeddings: false};
        const diff = countParameters(untied)["total"] - countParameters(base)["total"];
        assert.strictEqual(diff, 10000 * 512);
    });
});
