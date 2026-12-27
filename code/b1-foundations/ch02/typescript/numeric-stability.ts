/**
 * Numerically stable softmax, log-softmax, cross-entropy, and shape-checking matmul.
 * No dependencies. Exact parity with the Python version.
 */

// region: softmax
function softmax(logits: number[]): number[] {
  const maxVal = Math.max(...logits);
  const exps = logits.map(x => Math.exp(x - maxVal));
  const total = exps.reduce((a, b) => a + b, 0);
  return exps.map(e => e / total);
}

function logSoftmax(logits: number[]): number[] {
  const maxVal = Math.max(...logits);
  const logSumExp = Math.log(logits.reduce((s, x) => s + Math.exp(x - maxVal), 0));
  return logits.map(x => x - maxVal - logSumExp);
}
// endregion: softmax

// region: cross_entropy
function crossEntropyFromLogits(logits: number[], targetIndex: number): number {
  const logProbs = logSoftmax(logits);
  return -logProbs[targetIndex];
}

function klDivergence(p: number[], q: number[]): number {
  let result = 0;
  for (let i = 0; i < p.length; i++) {
    if (p[i] > 0) result += p[i] * Math.log2(p[i] / q[i]);
  }
  return result;
}
// endregion: cross_entropy

// region: matmul
class ShapeMismatchError extends Error {
  constructor(msg: string) { super(msg); this.name = "ShapeMismatchError"; }
}

function checkedMatmul(a: number[][], b: number[][]): number[][] {
  const m = a.length;
  if (m === 0) throw new ShapeMismatchError("matrix A has 0 rows");
  const kA = a[0].length;
  if (b.length === 0) throw new ShapeMismatchError("matrix B has 0 rows");
  const kB = b.length;
  const n = b[0].length;

  if (kA !== kB) {
    throw new ShapeMismatchError(
      `cannot multiply (${m}x${kA}) @ (${kB}x${n}): ` +
      `A has ${kA} columns but B has ${kB} rows`
    );
  }

  const result: number[][] = Array.from({length: m}, () => new Array(n).fill(0));
  for (let i = 0; i < m; i++)
    for (let j = 0; j < n; j++)
      for (let p = 0; p < kA; p++)
        result[i][j] += a[i][p] * b[p][j];
  return result;
}
// endregion: matmul

function main(): void {
  console.log("=== Numerical stability demonstrations ===");
  console.log();

  const largeLogits = [1000.0, 1001.0, 1002.0];
  const probs = softmax(largeLogits);
  console.log(`softmax([1000, 1001, 1002]) = [${probs.map(p => p.toFixed(4)).join(", ")}]`);
  console.log(`  sum = ${probs.reduce((a, b) => a + b, 0).toFixed(6)}`);
  console.log();

  const logits = [2.0, 1.0, 0.1];
  const loss = crossEntropyFromLogits(logits, 0);
  console.log(`cross_entropy([2.0, 1.0, 0.1], target=0) = ${loss.toFixed(4)}`);
  console.log();

  const a = [[1, 2, 3], [4, 5, 6]];
  const b = [[7, 8], [9, 10], [11, 12]];
  const c = checkedMatmul(a, b);
  const rows = c.map(row => "[" + row.map(v => String(Math.round(v))).join(", ") + "]").join(", ");
  console.log(`(2x3) @ (3x2) = [${rows}]`);
  console.log();

  try {
    checkedMatmul([[1, 2]], [[3, 4], [5, 6], [7, 8]]);
  } catch (e) {
    console.log(`Shape error: ${(e as Error).message}`);
  }
}

main();

export { softmax, logSoftmax, crossEntropyFromLogits, klDivergence, checkedMatmul, ShapeMismatchError };
