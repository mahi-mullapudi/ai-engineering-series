// Sampling strategies: greedy, temperature, top-k, top-p, min-p, beam search.
// Book 1, Chapter 10. TypeScript port — dependency-free.
// Uses identical xorshift32 PRNG for cross-language parity.
//
//   node sampling.ts

// region: prng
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

  nextFloat(): number {
    return this.nextU32() / 4294967296.0;
  }
}
// endregion: prng

// region: softmax
function softmax(logits: number[]): number[] {
  const maxL = Math.max(...logits);
  const exps = logits.map((l) => Math.exp(l - maxL));
  const total = exps.reduce((s, v) => s + v, 0);
  return exps.map((e) => e / total);
}
// endregion: softmax

// region: greedy
function greedyDecode(logits: number[]): number {
  let maxIdx = 0;
  for (let i = 1; i < logits.length; i++) {
    if (logits[i] > logits[maxIdx]) maxIdx = i;
  }
  return maxIdx;
}
// endregion: greedy

// region: temperature
function applyTemperature(logits: number[], temperature: number): number[] {
  if (temperature <= 0) throw new Error("temperature must be > 0");
  return logits.map((l) => l / temperature);
}
// endregion: temperature

// region: top-k
function applyTopK(logits: number[], k: number): number[] {
  if (k <= 0 || k >= logits.length) return [...logits];
  const indexed = logits.map((v, i) => ({ v, i }));
  indexed.sort((a, b) => b.v - a.v);
  const threshold = indexed[k - 1].v;
  return logits.map((l) => (l >= threshold ? l : -Infinity));
}
// endregion: top-k

// region: top-p
function applyTopP(logits: number[], p: number): number[] {
  if (p >= 1.0) return [...logits];
  if (p <= 0.0) throw new Error("p must be in (0, 1]");
  const probs = softmax(logits);
  const indexed = probs.map((v, i) => ({ v, i }));
  indexed.sort((a, b) => b.v - a.v);

  let cumsum = 0;
  const keepIndices = new Set<number>();
  for (const { v, i } of indexed) {
    cumsum += v;
    keepIndices.add(i);
    if (cumsum >= p) break;
  }
  return logits.map((l, i) => (keepIndices.has(i) ? l : -Infinity));
}
// endregion: top-p

// region: min-p
function applyMinP(logits: number[], minPVal: number): number[] {
  if (minPVal <= 0) return [...logits];
  const probs = softmax(logits);
  const maxProb = Math.max(...probs);
  const threshold = minPVal * maxProb;
  return logits.map((l, i) => (probs[i] >= threshold ? l : -Infinity));
}
// endregion: min-p

// region: sample
function sampleFromLogits(logits: number[], rng: Xorshift32): number {
  const probs = softmax(logits);
  const r = rng.nextFloat();
  let cumsum = 0;
  for (let i = 0; i < probs.length; i++) {
    cumsum += probs[i];
    if (r < cumsum) return i;
  }
  return probs.length - 1;
}
// endregion: sample

// region: compose
function sampleWithParams(
  logits: number[],
  rng: Xorshift32,
  temperature: number = 1.0,
  topK: number = 0,
  topP: number = 1.0,
  minPVal: number = 0.0,
): number {
  let working = applyTemperature(logits, temperature);
  if (topK > 0) working = applyTopK(working, topK);
  if (topP < 1.0) working = applyTopP(working, topP);
  if (minPVal > 0.0) working = applyMinP(working, minPVal);
  return sampleFromLogits(working, rng);
}
// endregion: compose

// region: beam-search
type LogProbsFn = (seq: number[]) => number[];

function beamSearch(
  logProbsFn: LogProbsFn,
  beamWidth: number = 3,
  maxSteps: number = 4,
  eosToken: number = -1,
): Array<[number[], number]> {
  let beams: Array<[number[], number]> = [[[], 0.0]];

  for (let step = 0; step < maxSteps; step++) {
    const candidates: Array<[number[], number]> = [];
    for (const [seq, score] of beams) {
      if (seq.length > 0 && seq[seq.length - 1] === eosToken) {
        candidates.push([seq, score]);
        continue;
      }
      const nextLogProbs = logProbsFn(seq);
      for (let tokenId = 0; tokenId < nextLogProbs.length; tokenId++) {
        candidates.push([[...seq, tokenId], score + nextLogProbs[tokenId]]);
      }
    }
    candidates.sort((a, b) => b[1] - a[1]);
    beams = candidates.slice(0, beamWidth);
  }
  return beams;
}
// endregion: beam-search

// region: demo
function main(): void {
  const logits = [2.0, 1.0, 0.5, -1.0, -2.0];
  let rng = new Xorshift32(42);

  console.log("=== Greedy ===");
  console.log(`Token: ${greedyDecode(logits)}`);

  console.log("");
  console.log("=== Temperature effects ===");
  for (const temp of [0.5, 1.0, 2.0]) {
    const probs = softmax(applyTemperature(logits, temp));
    const formatted = probs.map((p) => `'${p.toFixed(4)}'`);
    console.log(`  T=${temp.toFixed(1)}: [${formatted.join(", ")}]`);
  }

  console.log("");
  console.log("=== Sampling with params (seed=42) ===");
  rng = new Xorshift32(42);
  const tokens1: number[] = [];
  for (let i = 0; i < 10; i++) tokens1.push(sampleWithParams(logits, rng, 0.8, 0, 0.9));
  console.log(`  T=0.8, top_p=0.9: [${tokens1.join(", ")}]`);

  rng = new Xorshift32(42);
  const tokens2: number[] = [];
  for (let i = 0; i < 10; i++) tokens2.push(sampleWithParams(logits, rng, 0.8, 3));
  console.log(`  T=0.8, top_k=3:   [${tokens2.join(", ")}]`);

  console.log("");
  console.log("=== Beam search (toy) ===");
  const vocabSize = 3;
  function toyLm(seq: number[]): number[] {
    const base = [-1.0, -1.5, -2.0];
    if (seq.length > 0) {
      const shift = seq[seq.length - 1];
      return base.map((_, i) => base[(i - shift + vocabSize) % vocabSize]);
    }
    return base;
  }

  const beams = beamSearch(toyLm, 3, 3);
  for (const [seq, score] of beams) {
    console.log(`  [${seq.join(", ")}] score=${score.toFixed(3)}`);
  }
}

main();
// endregion: demo
