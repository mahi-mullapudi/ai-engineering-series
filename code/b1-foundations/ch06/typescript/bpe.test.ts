import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { trainBpe, encode, decode } from "./bpe.ts";

describe("BPE", () => {
  it("merge order is deterministic", () => {
    const corpus = "aaabdaaabac";
    const a = trainBpe(corpus, 5);
    const b = trainBpe(corpus, 5);
    assert.deepEqual(a.merges, b.merges);
  });

  it("round-trips ASCII", () => {
    const corpus = "the quick brown fox jumps over the lazy dog";
    const { merges, vocab } = trainBpe(corpus, 15);
    const encoded = encode(corpus, merges);
    const decoded = decode(encoded, vocab);
    assert.equal(decoded, corpus);
  });

  it("round-trips Unicode", () => {
    const corpus = "café résumé naïve";
    const { merges, vocab } = trainBpe(corpus, 10);
    const encoded = encode(corpus, merges);
    const decoded = decode(encoded, vocab);
    assert.equal(decoded, corpus);
  });

  it("round-trips emoji", () => {
    const text = "hello 🌍🎉 world 日本語";
    const corpus = "hello world test data";
    const { merges, vocab } = trainBpe(corpus, 5);
    const encoded = encode(text, merges);
    const decoded = decode(encoded, vocab);
    assert.equal(decoded, text);
  });

  it("round-trips empty string", () => {
    const corpus = "abc";
    const { merges, vocab } = trainBpe(corpus, 2);
    const encoded = encode("", merges);
    const decoded = decode(encoded, vocab);
    assert.equal(decoded, "");
  });

  it("no merges is identity encoding", () => {
    const text = "hello";
    const { merges, vocab } = trainBpe("x", 0);
    const encoder = new TextEncoder();
    const encoded = encode(text, merges);
    assert.deepEqual(encoded, Array.from(encoder.encode(text)));
    assert.equal(decode(encoded, vocab), text);
  });
});
