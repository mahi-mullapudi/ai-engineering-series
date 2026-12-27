/**
 * Dependency-free BPE trainer and encoder.
 *
 * Book 1, Chapter 6. TypeScript port of bpe.py.
 *
 *     node bpe.ts
 *     node --test bpe.test.ts
 */

// region: train
function getPairs(tokens: number[]): Map<string, number> {
  const pairs = new Map<string, number>();
  for (let i = 0; i < tokens.length - 1; i++) {
    const key = `${tokens[i]},${tokens[i + 1]}`;
    pairs.set(key, (pairs.get(key) ?? 0) + 1);
  }
  return pairs;
}

function mergePair(tokens: number[], pair: [number, number], newId: number): number[] {
  const out: number[] = [];
  let i = 0;
  while (i < tokens.length) {
    if (i < tokens.length - 1 && tokens[i] === pair[0] && tokens[i + 1] === pair[1]) {
      out.push(newId);
      i += 2;
    } else {
      out.push(tokens[i]);
      i += 1;
    }
  }
  return out;
}

function trainBpe(corpus: string, numMerges: number): {
  merges: [number, number][];
  vocab: Map<number, Uint8Array>;
} {
  const encoder = new TextEncoder();
  let tokens = Array.from(encoder.encode(corpus));
  const vocab = new Map<number, Uint8Array>();
  for (let i = 0; i < 256; i++) vocab.set(i, new Uint8Array([i]));
  const merges: [number, number][] = [];

  for (let i = 0; i < numMerges; i++) {
    const pairs = getPairs(tokens);
    if (pairs.size === 0) break;

    let bestKey = "";
    let bestA = -1;
    let bestB = -1;
    let bestCount = -1;
    for (const [key, count] of pairs) {
      const [ca, cb] = key.split(",").map(Number);
      if (count > bestCount || (count === bestCount && (ca > bestA || (ca === bestA && cb > bestB)))) {
        bestKey = key;
        bestA = ca;
        bestB = cb;
        bestCount = count;
      }
    }
    const [a, b] = [bestA, bestB] as [number, number];
    const newId = 256 + i;
    tokens = mergePair(tokens, [a, b], newId);
    merges.push([a, b]);
    const va = vocab.get(a)!;
    const vb = vocab.get(b)!;
    const merged = new Uint8Array(va.length + vb.length);
    merged.set(va);
    merged.set(vb, va.length);
    vocab.set(newId, merged);
  }

  return { merges, vocab };
}
// endregion: train

// region: encode
function encode(text: string, merges: [number, number][]): number[] {
  const encoder = new TextEncoder();
  let tokens = Array.from(encoder.encode(text));
  for (let i = 0; i < merges.length; i++) {
    tokens = mergePair(tokens, merges[i], 256 + i);
  }
  return tokens;
}
// endregion: encode

// region: decode
function decode(tokenIds: number[], vocab: Map<number, Uint8Array>): string {
  const decoder = new TextDecoder();
  let totalLen = 0;
  for (const tid of tokenIds) totalLen += vocab.get(tid)!.length;
  const buf = new Uint8Array(totalLen);
  let offset = 0;
  for (const tid of tokenIds) {
    const bytes = vocab.get(tid)!;
    buf.set(bytes, offset);
    offset += bytes.length;
  }
  return decoder.decode(buf);
}
// endregion: decode

// region: demo
function fmtList(arr: number[]): string {
  return `[${arr.join(", ")}]`;
}

function boolStr(v: boolean): string {
  return v ? "True" : "False";
}

function main(): void {
  const corpus = "the cat sat on the mat the cat ate the fat rat";
  const numMerges = 10;
  const { merges, vocab } = trainBpe(corpus, numMerges);

  console.log(`Corpus: "${corpus}"`);
  console.log(`Merges learned: ${numMerges}`);
  console.log();

  for (let i = 0; i < merges.length; i++) {
    const [a, b] = merges[i];
    const merged = vocab.get(256 + i)!;
    const decoder = new TextDecoder();
    console.log(`  Merge ${i}: (${a}, ${b}) -> ${256 + i} = "${decoder.decode(merged)}"`);
  }
  console.log();

  const testStr = "the cat";
  const encoded = encode(testStr, merges);
  const decoded = decode(encoded, vocab);
  console.log(`Encode "${testStr}": ${fmtList(encoded)}`);
  console.log(`Decode back: "${decoded}"`);
  console.log(`Round-trip OK: ${boolStr(decoded === testStr)}`);

  const emojiStr = "hello \u{1F30D} world";
  const encodedE = encode(emojiStr, merges);
  const decodedE = decode(encodedE, vocab);
  console.log(`\nEncode "${emojiStr}": ${fmtList(encodedE)}`);
  console.log(`Decode back: "${decodedE}"`);
  console.log(`Round-trip OK: ${boolStr(decodedE === emojiStr)}`);
}
// endregion: demo

main();

export { trainBpe, encode, decode, getPairs, mergePair };
