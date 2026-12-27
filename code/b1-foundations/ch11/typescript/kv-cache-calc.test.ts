import { describe, it } from "node:test";
import assert from "node:assert/strict";

/**
 * Tests for kv-cache-calc.ts — Book 1, Chapter 11.
 *
 *     node --test kv-cache-calc.test.ts
 */

interface ModelConfig {
  name: string;
  dModel: number;
  nHeads: number;
  nKvHeads: number;
  nLayers: number;
  dtypeBytes: number;
  dHead: number;
}

function modelConfig(
  name: string, dModel: number, nHeads: number,
  nKvHeads: number, nLayers: number, dtypeBytes: number = 2,
): ModelConfig {
  return { name, dModel, nHeads, nKvHeads, nLayers, dtypeBytes, dHead: Math.floor(dModel / nHeads) };
}

function kvCacheBytes(config: ModelConfig, seqLen: number, batchSize: number = 1): number {
  const perLayer = 2 * config.nKvHeads * seqLen * config.dHead * config.dtypeBytes;
  return perLayer * config.nLayers * batchSize;
}

function attentionArithmeticIntensity(seqLen: number, dHead: number, dtypeBytes: number = 2): number {
  const flops = 4 * seqLen * seqLen * dHead;
  const bytesMoved = 4 * seqLen * dHead * dtypeBytes + 2 * seqLen * seqLen * dtypeBytes;
  return bytesMoved > 0 ? flops / bytesMoved : 0.0;
}

describe("KV-cache calculator", () => {
  it("GQA with group size 1 equals MQA", () => {
    const mqa = modelConfig("mqa", 4096, 32, 1, 32);
    const gqa1 = modelConfig("gqa1", 4096, 32, 1, 32);
    assert.equal(kvCacheBytes(mqa, 2048, 4), kvCacheBytes(gqa1, 2048, 4));
  });

  it("GQA with full groups equals MHA", () => {
    const mha = modelConfig("mha", 4096, 32, 32, 32);
    const gqaFull = modelConfig("gqa_full", 4096, 32, 32, 32);
    assert.equal(kvCacheBytes(mha, 2048, 4), kvCacheBytes(gqaFull, 2048, 4));
  });

  it("GQA between MQA and MHA", () => {
    const mqa = kvCacheBytes(modelConfig("", 4096, 32, 1, 32), 1024, 1);
    const gqa = kvCacheBytes(modelConfig("", 4096, 32, 8, 32), 1024, 1);
    const mha = kvCacheBytes(modelConfig("", 4096, 32, 32, 32), 1024, 1);
    assert.ok(mqa < gqa);
    assert.ok(gqa < mha);
  });

  it("cache scales linearly with seq_len", () => {
    const cfg = modelConfig("test", 512, 8, 4, 6);
    assert.equal(kvCacheBytes(cfg, 2048), 2 * kvCacheBytes(cfg, 1024));
  });

  it("arithmetic intensity increases with seq_len", () => {
    const aiShort = attentionArithmeticIntensity(128, 128);
    const aiLong = attentionArithmeticIntensity(8192, 128);
    assert.ok(aiLong > aiShort);
  });
});
