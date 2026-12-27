/**
 * Character-level bigram and trigram language model.
 * No dependencies. Exact parity with the Python version.
 */

// Portable PRNG (mulberry32) — same sequence in Python, TypeScript, C#.
function mulberry32(state: number[]): number {
  state[0] = (state[0] + 0x6D2B79F5) >>> 0;
  let t = state[0];
  t = Math.imul(t ^ (t >>> 15), t | 1) >>> 0;
  t = (t ^ Math.imul(t ^ (t >>> 7), t | 61)) >>> 0;
  t = (t ^ (t >>> 14)) >>> 0;
  return t / 0x100000000;
}

// region: train
const CORPUS =
  "the cat sat on the mat and the dog sat on the log " +
  "the cat and the dog ran to the end of the road";

function buildNgramCounts(text: string, n: number): Map<string, Map<string, number>> {
  const counts = new Map<string, Map<string, number>>();
  for (let i = 0; i <= text.length - n; i++) {
    const context = text.slice(i, i + n - 1);
    const char = text[i + n - 1];
    if (!counts.has(context)) counts.set(context, new Map());
    const counter = counts.get(context)!;
    counter.set(char, (counter.get(char) ?? 0) + 1);
  }
  return counts;
}

function countsToProbs(counts: Map<string, Map<string, number>>): Map<string, Map<string, number>> {
  const probs = new Map<string, Map<string, number>>();
  for (const [context, counter] of counts) {
    const total = [...counter.values()].reduce((a, b) => a + b, 0);
    const dist = new Map<string, number>();
    for (const [ch, c] of counter) dist.set(ch, c / total);
    probs.set(context, dist);
  }
  return probs;
}
// endregion: train

// region: perplexity
function perplexity(text: string, probs: Map<string, Map<string, number>>, n: number): number {
  let logProbSum = 0;
  let count = 0;
  for (let i = 0; i <= text.length - n; i++) {
    const context = text.slice(i, i + n - 1);
    const char = text[i + n - 1];
    const p = probs.get(context)?.get(char) ?? 0;
    if (p === 0) return Infinity;
    logProbSum += Math.log2(p);
    count++;
  }
  if (count === 0) return Infinity;
  return 2 ** (-logProbSum / count);
}
// endregion: perplexity

// region: sample
function sample(probs: Map<string, Map<string, number>>, n: number, length: number, seed: number): string {
  const state = [seed >>> 0];
  const contexts = [...probs.keys()].sort();
  if (contexts.length === 0) return "";
  let context = contexts[Math.floor(mulberry32(state) * contexts.length)];
  const output = [...context];
  for (let i = 0; i < length; i++) {
    if (!probs.has(context)) {
      break;
    }
    const dist = probs.get(context)!;
    const chars = [...dist.keys()].sort();
    const weights = chars.map(c => dist.get(c)!);
    const r = mulberry32(state);
    let cumulative = 0;
    let char = chars[chars.length - 1];
    for (let j = 0; j < weights.length; j++) {
      cumulative += weights[j];
      if (r < cumulative) { char = chars[j]; break; }
    }
    output.push(char);
    context = n > 2 ? context.slice(1) + char : char;
  }
  return output.join("");
}
// endregion: sample

function main(): void {
  console.log("=== Character-level n-gram language model ===");
  console.log(`Corpus: ${CORPUS.length} characters, ${new Set(CORPUS).size} unique`);
  console.log();

  for (const [n, name] of [[2, "bigram"], [3, "trigram"]] as [number, string][]) {
    const counts = buildNgramCounts(CORPUS, n);
    const probs = countsToProbs(counts);
    const ppl = perplexity(CORPUS, probs, n);
    const generated = sample(probs, n, 60, 42);
    console.log(`${name} (n=${n}):`);
    console.log(`  contexts: ${probs.size}`);
    console.log(`  perplexity on training data: ${ppl.toFixed(2)}`);
    console.log(`  sample: '${generated}'`);
    console.log();
  }
}

main();

export { CORPUS, buildNgramCounts, countsToProbs, perplexity, sample };
