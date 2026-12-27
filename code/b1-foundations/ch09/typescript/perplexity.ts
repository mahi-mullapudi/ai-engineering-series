// Cross-entropy, perplexity, and scaling-law utilities.
// Book 1, Chapter 9. TypeScript port — dependency-free.
//
//   node perplexity.ts

// region: cross-entropy
function crossEntropyNats(logProbs: number[]): number {
  if (logProbs.length === 0) throw new Error("logProbs must not be empty");
  return -logProbs.reduce((s, v) => s + v, 0) / logProbs.length;
}
// endregion: cross-entropy

// region: perplexity
function perplexity(logProbs: number[]): number {
  return Math.exp(crossEntropyNats(logProbs));
}
// endregion: perplexity

// region: nats-bits
function natsToBits(nats: number): number {
  return nats / Math.LN2;
}

function bitsToNats(bits: number): number {
  return bits * Math.LN2;
}
// endregion: nats-bits

// region: bits-per-byte
function bitsPerByte(crossEntropyNatsVal: number, avgBytesPerToken: number): number {
  if (avgBytesPerToken <= 0) throw new Error("avgBytesPerToken must be positive");
  return natsToBits(crossEntropyNatsVal) / avgBytesPerToken;
}
// endregion: bits-per-byte

// region: scaling-law
function fitPowerLaw(compute: number[], loss: number[]): [number, number, number] {
  if (compute.length < 3 || compute.length !== loss.length) {
    throw new Error("need at least 3 matched (compute, loss) points");
  }

  const cEst = Math.min(...loss) * 0.95;

  const logC = compute.map((c) => Math.log(c));
  const logL = loss.map((l) => Math.log(l - cEst));

  const n = logC.length;
  const sumX = logC.reduce((s, v) => s + v, 0);
  const sumY = logL.reduce((s, v) => s + v, 0);
  const sumXX = logC.reduce((s, v) => s + v * v, 0);
  const sumXY = logC.reduce((s, v, i) => s + v * logL[i], 0);

  const denom = n * sumXX - sumX * sumX;
  if (Math.abs(denom) < 1e-15) {
    throw new Error("degenerate data: all compute values are equal");
  }

  const negB = (n * sumXY - sumX * sumY) / denom;
  const logA = (sumY - negB * sumX) / n;

  return [Math.exp(logA), -negB, cEst];
}

function predictLoss(compute: number, a: number, b: number, c: number): number {
  return a * Math.pow(compute, -b) + c;
}
// endregion: scaling-law

// region: demo
function main(): void {
  console.log("=== Cross-entropy and perplexity ===");
  const lossNats = 2.3;
  const ppl = Math.exp(lossNats);
  console.log(`Loss: ${lossNats} nats`);
  console.log(`Loss in bits: ${natsToBits(lossNats).toFixed(4)}`);
  console.log(`Perplexity: ${ppl.toFixed(2)}`);
  console.log(`Interpretation: the model is as uncertain as choosing`);
  console.log(`  uniformly among ~${Math.round(ppl)} tokens at each position.`);

  console.log("");
  console.log("=== Tokeniser comparison (BPB) ===");
  const bpbA = bitsPerByte(2.3, 4.2);
  const bpbB = bitsPerByte(0.7, 1.0);
  console.log(`Model A (BPE, 4.2 bytes/tok): PPL=${Math.exp(2.3).toFixed(1)}, BPB=${bpbA.toFixed(4)}`);
  console.log(`Model B (char, 1.0 bytes/tok): PPL=${Math.exp(0.7).toFixed(1)}, BPB=${bpbB.toFixed(4)}`);
  console.log(`Raw perplexity says A is far worse (${Math.round(Math.exp(2.3))} vs ${Math.round(Math.exp(0.7))})`);
  console.log(`BPB says A is actually better (${bpbA.toFixed(3)} vs ${bpbB.toFixed(3)})`);

  console.log("");
  console.log("=== Scaling law fit ===");
  const computePts = [1e17, 1e18, 1e19, 1e20, 1e21];
  const lossPts = [3.4, 2.9, 2.5, 2.2, 2.0];
  const [a, b, c] = fitPowerLaw(computePts, lossPts);
  console.log(`Fitted: L = ${a.toFixed(4)} * C^(-${b.toFixed(4)}) + ${c.toFixed(4)}`);
  for (let i = 0; i < computePts.length; i++) {
    const pred = predictLoss(computePts[i], a, b, c);
    console.log(`  C=${computePts[i].toExponential(0)}: actual=${lossPts[i].toFixed(2)}, predicted=${pred.toFixed(2)}`);
  }
}

main();
// endregion: demo
